use crate::game::Game;
use crate::rules::*;
use pyo3::{exceptions::PyValueError, prelude::*};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use serde_json::json;
use std::time::Instant;

fn pool(n: usize) -> PyResult<rayon::ThreadPool> {
    if !(1..=128).contains(&n) {
        return Err(PyValueError::new_err("workers"));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass]
struct Batch {
    games: Vec<Game>,
    workers: rayon::ThreadPool,
}
#[pymethods]
impl Batch {
    #[new]
    fn new(
        seeds: Vec<u64>,
        level: &Bound<'_, PyAny>,
        first: Vec<usize>,
        workers: usize,
    ) -> PyResult<Self> {
        let levels = match level.extract::<u8>() {
            Ok(rank) if (2..=14).contains(&rank) => vec![rank; seeds.len()],
            Ok(_) => return Err(PyValueError::new_err("level must be 2..14")),
            Err(_) => level.extract::<Vec<u8>>()?,
        };
        if seeds.len() != first.len()
            || seeds.len() != levels.len()
            || levels.iter().any(|rank| !(2..=14).contains(rank))
            || first.iter().any(|&s| s >= 4)
        {
            return Err(PyValueError::new_err("bad deal parameters"));
        }
        Ok(Self {
            games: seeds
                .into_iter()
                .zip(first)
                .zip(levels)
                .map(|((seed, s), rank)| Game::new(seed, rank, s))
                .collect(),
            workers: pool(workers)?,
        })
    }
    fn views(&mut self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = self.workers.install(|| {
                self.games
                    .par_iter_mut()
                    .map(Game::view)
                    .collect::<Vec<_>>()
            });
            serde_json::to_string(&rows).unwrap()
        })
    }
    fn step(&mut self, py: Python<'_>, indices: Vec<i32>) -> PyResult<()> {
        if indices.len() != self.games.len()
            || self.games.iter().zip(&indices).any(|(g, &i)| {
                if g.done {
                    i != -1
                } else {
                    i < 0 || i as usize >= g.actions.len()
                }
            })
        {
            return Err(PyValueError::new_err("illegal action or stale batch"));
        }
        py.detach(|| {
            self.workers.install(|| {
                self.games.par_iter_mut().zip(indices).for_each(|(g, i)| {
                    if i >= 0 {
                        g.step(i as usize)
                    }
                })
            })
        });
        Ok(())
    }
}

fn checked_hand(cards: &[u8], level: u8) -> PyResult<Hand> {
    let mut h = [0; 54];
    if !(2..=14).contains(&level) {
        return Err(PyValueError::new_err("level"));
    }
    for &c in cards {
        if c >= 54 || h[c as usize] >= 2 {
            return Err(PyValueError::new_err("invalid card"));
        }
        h[c as usize] += 1;
    }
    Ok(h)
}

#[pyfunction]
#[pyo3(signature = (cards, level, target=None))]
fn actions(cards: Vec<u8>, level: u8, target: Option<(Vec<u8>, String)>) -> PyResult<Vec<String>> {
    let h = checked_hand(&cards, level)?;
    // Resolve the physical cards and exact declaration with the same engine
    // as Batch. No other player's private hand is needed for a live decision.
    let top = if let Some((played, id)) = target {
        let hand = checked_hand(&played, level)?;
        Some(
            legal(&hand, level, None)
                .into_iter()
                .find(|a| a.cards.len() == played.len() && a.id() == id)
                .ok_or_else(|| PyValueError::new_err("invalid table declaration"))?,
        )
    } else {
        None
    };
    Ok(legal(&h, level, top.as_ref())
        .iter()
        .map(Action::id)
        .collect())
}

#[pyfunction]
fn remaining(cards: Vec<u8>, level: u8, plays: Vec<Vec<u8>>) -> PyResult<Vec<[u8; 7]>> {
    if cards.len() > 27 {
        return Err(PyValueError::new_err("too many cards"));
    }
    let hand = checked_hand(&cards, level)?;
    crate::remaining::describe(&hand, level, &plays)
        .ok_or_else(|| PyValueError::new_err("play exceeds hand"))
}

#[pyfunction]
fn stress(py: Python<'_>, start: u64, count: u64, workers: usize) -> PyResult<String> {
    let pool = pool(workers)?;
    let t = Instant::now();
    let results = py.detach(|| {
        pool.install(|| {
            (start..start + count)
                .into_par_iter()
                .map(|seed| {
                    let mut g = Game::new(seed, 2 + (seed % 13) as u8, seed as usize % 4);
                    let mut rng = StdRng::seed_from_u64(!seed);
                    let mut path = Vec::new();
                    let mut latency = [Vec::new(), Vec::new(), Vec::new()];
                    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        while !g.done {
                            let n = g.left[g.turn];
                            let timer = Instant::now();
                            g.enumerate();
                            if seed % 100 == 0 || count <= 2000 {
                                latency[(n as usize - 1) / 9]
                                    .push(timer.elapsed().as_nanos() as u64);
                            }
                            let index = rng.gen_range(0..g.actions.len());
                            path.push(index);
                            g.step(index);
                        }
                    }))
                    .is_ok();
                    (g.steps, latency, if ok { None } else { Some((seed, path)) })
                })
                .collect::<Vec<_>>()
        })
    });
    let secs = t.elapsed().as_secs_f64();
    let steps = results.iter().map(|r| r.0).sum::<usize>();
    let mut bins = Vec::new();
    for j in 0..3 {
        let mut ns: Vec<_> = results
            .iter()
            .flat_map(|r| r.1[j].iter().copied())
            .collect();
        ns.sort_unstable();
        if !ns.is_empty() {
            bins.push(json!({"hand_max":9*(j+1),"n":ns.len(),"p50_ns":ns[ns.len()/2],"p95_ns":ns[ns.len()*95/100]}));
        }
    }
    Ok(
        json!({"start":start,"count":count,"workers":workers,"steps":steps,"seconds":secs,
        "games_s":count as f64/secs,"decisions_s":steps as f64/secs,
        "max_steps":results.iter().map(|r|r.0).max(),"enumeration":bins,
        "failures":results.iter().filter_map(|r|r.2.as_ref()).collect::<Vec<_>>()})
        .to_string(),
    )
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()?;
    m.add_function(wrap_pyfunction!(actions, m)?)?;
    m.add_function(wrap_pyfunction!(remaining, m)?)?;
    m.add_function(wrap_pyfunction!(stress, m)?)?;
    Ok(())
}
