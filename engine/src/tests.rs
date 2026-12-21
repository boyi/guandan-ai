use super::{game::Game, rules::*};

#[test]
fn remaining_matches_unrestricted_leads() {
    use crate::remaining::describe;
    use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
    use std::collections::HashMap;

    // Independent reference: exhaust physical lead actions, including all
    // legal declarations. Fix one card per partition to skip permutations.
    fn exhaustive(h: Hand, level: u8, cache: &mut HashMap<Hand, u8>) -> u8 {
        if let Some(&n) = cache.get(&h) {
            return n;
        }
        let Some(pivot) = h.iter().position(|&n| n != 0) else {
            return 0;
        };
        let best = legal(&h, level, None)
            .into_iter()
            .filter(|a| a.cards.contains(&(pivot as u8)))
            .map(|a| {
                let mut left = h;
                for c in a.cards {
                    left[c as usize] -= 1;
                }
                1 + exhaustive(left, level, cache)
            })
            .min()
            .unwrap();
        cache.insert(h, best);
        best
    }

    let mut rng = StdRng::seed_from_u64(33);
    for level in 2..=14 {
        let wild = (level - 2) * 4 + 2;
        let mut deck: Vec<_> = (0..54).filter(|&i| i != wild).cycle().take(106).collect();
        for i in 0..20 {
            deck.shuffle(&mut rng);
            let mut h = [0; 54];
            for &c in &deck[..9] {
                h[c as usize] += 1;
            }
            h[wild as usize] = i % 3;
            let mut moves = vec![vec![]];
            moves.extend(legal(&h, level, None).into_iter().map(|a| a.cards));
            let mut cache = HashMap::new();
            for (a, summary) in moves.iter().zip(describe(&h, level, &moves).unwrap()) {
                let mut left = h;
                for &c in a {
                    left[c as usize] -= 1;
                }
                assert_eq!(
                    summary[0],
                    exhaustive(left, level, &mut cache),
                    "level={level} hand={left:?}"
                );
            }
        }
    }
}

#[test]
fn comparison() {
    let a = |kind, power, n| Action {
        kind,
        power,
        cards: vec![0; n],
        wild: vec![],
    };
    let chain = [
        a(SINGLE, 17, 1),
        a(BOMB, 2, 4),
        a(BOMB, 15, 4),
        a(BOMB, 2, 5),
        a(FLUSH, 5, 5),
        a(FLUSH, 14, 5),
        a(BOMB, 2, 6),
        a(BOMB, 14, 10),
        a(KINGS, 18, 4),
    ];
    for pair in chain.windows(2) {
        assert!(pair[1].beats(&pair[0]));
        assert!(!pair[0].beats(&pair[1]));
    }
    assert!(!a(PAIR, 4, 2).beats(&a(SINGLE, 3, 1)));
}
#[test]
fn lead_and_wind() {
    let mut g = Game::new(0, 2, 0);
    g.enumerate();
    assert!(g.actions.iter().all(|a| a.kind != PASS));
    // Move all but a single to the table while preserving the deck.
    let single = g.actions[0].cards[0] as usize;
    for i in 0..54 {
        g.played[i] = g.hands[0][i];
    }
    g.hands[0] = [0; 54];
    g.hands[0][single] = 1;
    g.played[single] -= 1;
    g.left[0] = 1;
    g.actions.clear();
    g.enumerate();
    g.step(0);
    for seat in 1..=3 {
        assert_eq!(g.turn, seat);
        g.enumerate();
        assert_eq!(g.actions[0].kind, PASS);
        g.step(0);
    }
    assert_eq!(g.turn, 2);
    assert!(g.top.is_none());
}

#[test]
fn terminal_scores_and_double_finish() {
    for (order, reward) in [
        (vec![0, 2], 1.),
        (vec![0, 1, 2], 2. / 3.),
        (vec![0, 3, 1], 1. / 3.),
    ] {
        let mut game = Game::new(123, 2, 0);
        game.order = order;
        game.settle();
        assert!(game.done);
        assert_eq!(game.rewards, [reward, -reward, reward, -reward]);
        assert_eq!(game.order.len(), if reward == 1. { 2 } else { 4 });
        assert!(game.view()["legal"].as_array().unwrap().is_empty());
    }
}
