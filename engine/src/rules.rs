// Physical cards: rank-major 2..A, suits clubs/diamonds/hearts/spades, then jokers.
pub type Hand = [u8; 54];
pub const PASS: u8 = 0;
pub const SINGLE: u8 = 1;
pub const PAIR: u8 = 2;
pub const TRIPLE: u8 = 3;
pub const HOUSE: u8 = 4;
pub const STRAIGHT: u8 = 5;
pub const PAIRS: u8 = 6;
pub const TRIPLES: u8 = 7;
pub const BOMB: u8 = 8;
pub const FLUSH: u8 = 9;
pub const KINGS: u8 = 10;

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Action {
    pub kind: u8,
    pub power: u8,
    pub cards: Vec<u8>,
    pub wild: Vec<u8>,
}

fn tier(kind: u8, n: usize) -> usize {
    match kind {
        KINGS => 20,
        FLUSH => 6,
        BOMB if n >= 6 => n + 1,
        BOMB => n,
        PASS => 0,
        _ => 1,
    }
}
impl Action {
    pub fn id(&self) -> String {
        fn list(cards: &[u8]) -> String {
            cards
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(",")
        }
        format!(
            "{}:{}:{}:{}",
            self.kind,
            self.power,
            list(&self.cards),
            list(&self.wild)
        )
    }
    pub fn beats(&self, other: &Self) -> bool {
        let a = tier(self.kind, self.cards.len());
        let b = tier(other.kind, other.cards.len());
        a > b || (a == b && self.kind == other.kind && self.power > other.power)
    }
}

pub fn rank(card: u8) -> u8 {
    if card < 52 {
        card / 4 + 2
    } else {
        card - 37
    }
}
pub fn strength(r: u8, level: u8) -> u8 {
    if r >= 15 {
        r + 1
    } else if r == level {
        15
    } else {
        r
    }
}

// Each group requests 'count' cards of one declared rank. Physical copies of
// the same card are interchangeable. Wilds are a shared resource across groups.
struct Generator<'a> {
    by_rank: [Vec<u8>; 17],
    wc: u8,
    nw: u8,
    target: Option<&'a Action>,
    actions: Vec<Action>,
    cards: Vec<u8>,
    wild: Vec<u8>,
}
impl Generator<'_> {
    fn allowed(&self, k: u8, p: u8, n: usize) -> bool {
        self.target.is_none_or(|t| {
            let (a, b) = (tier(k, n), tier(t.kind, t.cards.len()));
            a > b || (a == b && k == t.kind && p > t.power)
        })
    }
    fn emit(&mut self, k: u8, p: u8) {
        if !self.allowed(k, p, self.cards.len()) {
            return;
        }
        let mut cards = self.cards.clone();
        cards.sort_unstable();
        let mut wild = self.wild.clone();
        wild.sort_unstable();
        self.actions.push(Action {
            kind: k,
            power: p,
            cards,
            wild,
        });
    }
    fn group(&mut self, k: u8, p: u8, groups: &[(u8, u8)], start: usize) {
        if groups.is_empty() {
            if k == STRAIGHT {
                let mut suits = self.cards.iter().filter(|&&c| c != self.wc).map(|c| c % 4);
                let suit = suits.next().unwrap();
                if suits.all(|s| s == suit) {
                    self.emit(FLUSH, p);
                    if self.wild.is_empty() {
                        return;
                    }
                }
            }
            self.emit(k, p);
            return;
        }
        let (r, n) = groups[0];
        let total = self.by_rank[r as usize].len();
        let free = if r <= 14 {
            self.nw as usize - self.wild.len()
        } else {
            0
        };
        if total - start + free < n as usize {
            return;
        }
        for i in start..total {
            let card = self.by_rank[r as usize][i];
            if i > start && self.by_rank[r as usize][i - 1] == card {
                continue;
            }
            self.cards.push(card);
            self.same_rank(k, p, groups, i + 1);
            self.cards.pop();
        }
        // Choose wild cards last. Once selected, no further natural cards
        // can be chosen for this group, eliminating permutation duplicates.
        if free >= n as usize {
            for _ in 0..n {
                self.cards.push(self.wc);
                self.wild.push(r);
            }
            self.group(k, p, &groups[1..], 0);
            self.cards.truncate(self.cards.len() - n as usize);
            self.wild.truncate(self.wild.len() - n as usize);
        }
    }
    fn same_rank(&mut self, k: u8, p: u8, groups: &[(u8, u8)], start: usize) {
        let (r, n) = groups[0];
        if n == 1 {
            self.group(k, p, &groups[1..], 0);
        } else {
            let mut rest = [(0, 0); 5];
            rest[..groups.len()].copy_from_slice(groups);
            rest[0] = (r, n - 1);
            self.group(k, p, &rest[..groups.len()], start);
        }
    }
}

pub fn legal(hand: &Hand, level: u8, target: Option<&Action>) -> Vec<Action> {
    let wc = (level - 2) * 4 + 2;
    let mut g = Generator {
        by_rank: Default::default(),
        wc,
        nw: hand[wc as usize],
        target,
        cards: Vec::with_capacity(10),
        wild: Vec::with_capacity(2),
        actions: vec![],
    };
    if target.is_some() {
        g.actions.push(Action::default());
    }
    for (i, &n) in hand.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let c = i as u8;
        let r = rank(c);
        if c != wc {
            g.by_rank[r as usize].extend(std::iter::repeat_n(c, n as usize));
        }
        g.cards.push(c);
        g.emit(SINGLE, strength(r, level));
        g.cards.clear();
    }
    for r in 2..=16 {
        let p = strength(r, level);
        let available = g.by_rank[r as usize].len() as u8 + if r < 15 { g.nw } else { 0 };
        for n in 2..=available {
            let k = match n {
                2 => PAIR,
                3 => TRIPLE,
                _ => BOMB,
            };
            if g.allowed(k, p, n as usize) {
                g.group(k, p, &[(r, n)], 0);
            }
        }
        if available >= 3 && g.allowed(HOUSE, p, 5) {
            for q in 2..=16 {
                if q != r {
                    g.group(HOUSE, p, &[(r, 3), (q, 2)], 0);
                }
            }
        }
    }
    for (kind, width, count) in [(STRAIGHT, 5u8, 1u8), (PAIRS, 3, 2), (TRIPLES, 2, 3)] {
        for hi in width..=14 {
            if !g.allowed(kind, hi, 6) && !(kind == STRAIGHT && g.allowed(FLUSH, hi, 5)) {
                continue;
            }
            let mut groups = [(0, 0); 5];
            let mut need = 0;
            for j in 0..width {
                let r = if hi - j == 1 { 14 } else { hi - j };
                groups[j as usize] = (r, count);
                need += count.saturating_sub(g.by_rank[r as usize].len() as u8);
            }
            if need <= g.nw {
                g.group(kind, hi, &groups[..width as usize], 0);
            }
        }
    }
    if hand[52] == 2 && hand[53] == 2 {
        g.cards.extend([52, 52, 53, 53]);
        g.emit(KINGS, 18);
    }
    g.actions.sort_unstable();
    g.actions.dedup();
    g.actions
}
