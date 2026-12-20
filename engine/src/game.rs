use crate::rules::*;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde_json::{json, Value};

pub struct Game {
    pub hands: [Hand; 4],
    pub played: Hand,
    pub left: [u8; 4],
    pub level: u8,
    pub turn: usize,
    pub top: Option<Action>,
    pub owner: usize,
    pub order: Vec<usize>,
    pub pending: u8,
    pub steps: usize,
    pub actions: Vec<Action>,
    pub rewards: [f64; 4],
    pub done: bool,
}
impl Game {
    pub fn new(seed: u64, level: u8, first: usize) -> Self {
        let mut deck: Vec<_> = (0..108).map(|i| i % 54).collect();
        deck.shuffle(&mut StdRng::seed_from_u64(seed));
        let mut hands = [[0; 54]; 4];
        for (i, c) in deck.into_iter().enumerate() {
            hands[i % 4][c] += 1;
        }
        Self {
            hands,
            played: [0; 54],
            left: [27; 4],
            level,
            turn: first,
            top: None,
            owner: first,
            order: vec![],
            pending: 0,
            steps: 0,
            actions: vec![],
            rewards: [0.; 4],
            done: false,
        }
    }
    pub fn enumerate(&mut self) {
        if self.actions.is_empty() && !self.done {
            self.actions = legal(&self.hands[self.turn], self.level, self.top.as_ref());
        }
    }
    pub(crate) fn settle(&mut self) {
        let winner = self.order[0];
        let second = self.order[1];
        let double = winner % 2 == second % 2;
        if !double && self.order.len() < 3 {
            return;
        }
        if !double {
            self.order.push(6 - self.order.iter().sum::<usize>());
        }
        let reward = if double {
            1.
        } else if self.order[2] % 2 == winner % 2 {
            2. / 3.
        } else {
            1. / 3.
        };
        self.rewards = std::array::from_fn(|s| if s % 2 == winner % 2 { reward } else { -reward });
        self.done = true;
    }
    // Accept only indices into this turn's engine-generated, immutable action set.
    pub fn step(&mut self, index: usize) {
        assert!(!self.done && self.left[self.turn] > 0);
        let a = self.actions.swap_remove(index);
        self.actions.clear();
        self.steps += 1;
        assert!(self.steps <= 432);
        if a.kind == PASS {
            assert!(self.top.is_some() && self.pending > 0);
            self.pending -= 1;
        } else {
            assert!(self.top.as_ref().is_none_or(|t| a.beats(t)));
            for &c in &a.cards {
                let n = &mut self.hands[self.turn][c as usize];
                assert!(*n > 0);
                *n -= 1;
                self.played[c as usize] += 1;
                self.left[self.turn] -= 1;
            }
            self.owner = self.turn;
            self.top = Some(a);
            if self.left[self.turn] == 0 {
                self.order.push(self.turn);
                if self.order.len() >= 2 {
                    self.settle();
                }
            }
            self.pending = (0..4)
                .filter(|&s| s != self.turn && self.left[s] > 0)
                .count() as u8;
        }
        for c in 0..54 {
            assert_eq!(
                self.played[c] + self.hands.iter().map(|h| h[c]).sum::<u8>(),
                2
            );
        }
        for s in 0..4 {
            assert_eq!(self.left[s], self.hands[s].iter().sum::<u8>());
        }
        if self.done {
            return;
        }
        if self.pending == 0 {
            self.turn = if self.left[self.owner] > 0 {
                self.owner
            } else {
                (self.owner + 2) % 4
            };
            self.top = None;
        } else {
            loop {
                self.turn = (self.turn + 1) % 4;
                if self.left[self.turn] > 0 {
                    break;
                }
            }
        }
        assert!(self.left[self.turn] > 0);
    }
    pub fn view(&mut self) -> Value {
        self.enumerate();
        json!({"hands":self.hands.iter().map(|h|h.as_slice()).collect::<Vec<_>>(),
              "played":self.played.as_slice(),"left":self.left,"level":self.level,
              "turn":self.turn,"top":self.top.as_ref().map(Action::id),"owner":self.owner,
              "order":self.order,"rewards":self.rewards,"done":self.done,
              "legal":self.actions.iter().map(Action::id).collect::<Vec<_>>()})
    }
}
