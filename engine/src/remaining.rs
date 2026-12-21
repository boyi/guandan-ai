//! Unopposed hand decomposition. This describes a candidate, never filters one.
use crate::rules::{rank, Hand};
use std::collections::HashMap;

// Natural ranks 2..A, small and large jokers, then unassigned heart level cards.
type Ranks = [u8; 16];
const WILD: usize = 15;

fn ranks(cards: &Hand, level: u8) -> Ranks {
    let mut r = [0; 16];
    for (i, &n) in cards.iter().enumerate() {
        r[rank(i as u8) as usize - 2] += n;
    }
    let index = level as usize - 2;
    r[WILD] = cards[4 * index + 2];
    r[index] -= r[WILD];
    r
}

// With no runs left to play, ordinary rank names are interchangeable. Keep
// joker pairs separate: they may be carried, but never supply a triple.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Groups {
    sizes: [u8; 11],
    joker_pairs: u8,
    wild: u8,
}

#[derive(Default)]
struct Solver {
    groups: HashMap<Groups, u8>,
    hands: HashMap<Ranks, u8>,
}

impl Solver {
    fn plain(&mut self, g: Groups) -> u8 {
        if let Some(&n) = self.groups.get(&g) {
            return n;
        }
        let mut best = 27;
        if g.wild > 0 {
            // Includes empty ranks. A wild left alone can always lead as a single.
            for n in 0..10 {
                if g.sizes[n] != 0 {
                    let mut next = g;
                    next.wild -= 1;
                    next.sizes[n] -= 1;
                    next.sizes[n + 1] += 1;
                    best = best.min(self.plain(next));
                }
            }
        } else {
            // Each nonempty rank fits one lead (up to a ten-card bomb).
            // Two unused joker pairs form one four-joker bomb.
            best = 13 - g.sizes[0] + u8::from(g.joker_pairs != 0);
            for t in 3..=10 {
                if g.sizes[t] == 0 {
                    continue;
                }
                let mut rest = g;
                rest.sizes[t] -= 1;
                // Remove the triple's entire rank while picking a distinct pair.
                if g.joker_pairs > 0 {
                    let mut next = rest;
                    next.joker_pairs -= 1;
                    next.sizes[t - 3] += 1;
                    best = best.min(1 + self.plain(next));
                }
                for p in 2..=10 {
                    if rest.sizes[p] != 0 {
                        let mut next = rest;
                        next.sizes[p] -= 1;
                        next.sizes[t - 3] += 1;
                        next.sizes[p - 2] += 1;
                        best = best.min(1 + self.plain(next));
                    }
                }
            }
        }
        self.groups.insert(g, best);
        best
    }

    fn leads(&mut self, r: Ranks) -> u8 {
        if let Some(&n) = self.hands.get(&r) {
            return n;
        }
        let mut groups = Groups {
            sizes: [0; 11],
            joker_pairs: u8::from(r[13] == 2) + u8::from(r[14] == 2),
            wild: r[WILD],
        };
        for &n in &r[..13] {
            groups.sizes[n as usize] += 1;
        }
        let mut best = self.plain(groups) + u8::from(r[13] == 1) + u8::from(r[14] == 1);
        // Any partition can play all its runs first. Suits affect strength,
        // never lead count (a suited straight consumes one lead too). A wild
        // used instead of an available natural can swap into its later group.
        for (width, copies) in [(5, 1u8), (3, 2), (2, 3)] {
            'window: for start in 0..=14 - width {
                let mut next = r;
                for pos in start..start + width {
                    let i = (pos + 12) % 13; // A,2,3,...,K,A
                    let take = copies.min(next[i]);
                    if copies - take > next[WILD] {
                        continue 'window;
                    }
                    next[WILD] -= copies - take;
                    next[i] -= take;
                }
                best = best.min(1 + self.leads(next));
            }
        }
        self.hands.insert(r, best);
        best
    }
}

fn patterns(r: &Ranks) -> (u16, u16) {
    let mut bombs = u16::from(r[13] == 2 && r[14] == 2) << 13;
    let mut bits = 0;
    for (i, &count) in r[..13].iter().enumerate() {
        bombs |= u16::from(count >= 4) << i;
        bits |= u16::from(count > 0) << (i + 1);
    }
    bits |= bits >> 13;
    let windows = bits & (bits >> 1) & (bits >> 2) & (bits >> 3) & (bits >> 4);
    (bombs, windows)
}

pub fn describe(hand: &Hand, level: u8, plays: &[Vec<u8>]) -> Option<Vec<[u8; 7]>> {
    let original = ranks(hand, level);
    let (bombs, runs) = patterns(&original);
    let mut solver = Solver::default();
    plays
        .iter()
        .map(|play| {
            let mut left = *hand;
            for &card in play {
                let n = left.get_mut(card as usize)?;
                *n = n.checked_sub(1)?;
            }
            let r = ranks(&left, level);
            let (remaining_bombs, remaining_runs) = patterns(&r);
            Some([
                solver.leads(r),
                r[..15].iter().filter(|&&n| n == 1).count() as u8,
                r[WILD],
                remaining_bombs.count_ones() as u8,
                remaining_runs.count_ones() as u8,
                (bombs & !remaining_bombs).count_ones() as u8,
                (runs & !remaining_runs).count_ones() as u8,
            ])
        })
        .collect()
}
