//! Safe zero-eval deterministic IEEE-754 float64 mathematical canvas DSL engine.
//!
//! Features:
//! - Bounded recursive-descent AST compiler (zero `eval`, max 700 tokens, depth <= 28, <= 48 stmts).
//! - Slot-indexed variable storage (zero per-pixel HashMap lookups) + `rayon` parallel row rendering.
//! - Anti-aliased SDF geometric primitives (`circle`, `ring`, `rect`, `line`) for technical diagrams.
//! - Deterministic `SHA-256` over raw `RGB8` bytes and PNG encoding.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_TOKENS: usize = 1200;
const MAX_DEPTH: usize = 28;
const MAX_STMTS: usize = 48;
const MAX_CODE_LEN: usize = 4096;
const MAX_LABELS: usize = 32;

const SLOT_X: usize = 0;
const SLOT_Y: usize = 1;
const SLOT_ASPECT: usize = 2;
const SLOT_R: usize = 3;
const SLOT_G: usize = 4;
const SLOT_B: usize = 5;
const SLOT_A: usize = 6;

fn default_label_color() -> String {
    "#E2E8F0".into()
}

fn default_label_scale() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasLabel {
    pub text: String,
    pub x: f64,
    pub y: f64,
    #[serde(default = "default_label_color")]
    pub color: String,
    #[serde(default = "default_label_scale")]
    pub scale: f64,
}

#[derive(Debug, Clone)]
pub struct CanvasRender {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    #[allow(dead_code)]
    pub rgb: Vec<u8>,
    #[allow(dead_code)]
    pub has_alpha: bool,
    pub sha256: String,
    pub render_ms: f64,
    pub code_bytes: usize,
    /// What the picture can't tell: colors out of range, values that were made up, a program that draws nothing.
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompiledCanvas {
    stmts: Vec<Stmt>,
    slot_names: HashMap<String, usize>,
    num_slots: usize,
    uses_alpha: bool,
    /// The program sets r, g and b. Without them its last value is a grey.
    uses_color: bool,
    uses_equal: bool,
    /// Shapes that have a name and that nothing uses afterwards.
    unseen: Vec<String>,
    pub code_bytes: usize,
}

#[derive(Debug, Clone)]
struct Stmt {
    target: Option<usize>,
    expr: Expr,
}

#[derive(Debug, Clone, Copy)]
enum UnOp {
    Neg,
    Not,
    Abs,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Inv,
    Floor,
    Ceil,
    Round,
    Fract,
    Sign,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Min,
    Max,
    Atan2,
    Step,
    Hypot,
    Noise,
    Fbm,
}

#[derive(Debug, Clone, Copy)]
enum TerOp {
    Cond,
    Clamp,
    Mix,
    Smoothstep,
}

#[derive(Debug, Clone)]
enum Expr {
    Num(f64),
    Var(usize),
    Un(UnOp, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ter(TerOp, Box<Expr>, Box<Expr>, Box<Expr>),
    Circle(Vec<Expr>),
    Ring(Vec<Expr>),
    Rect(Vec<Expr>),
    Line(Vec<Expr>),
    Ellipse(Vec<Expr>),
    Arrow(Vec<Expr>),
    Tri(Vec<Expr>),
    Grid(Vec<Expr>),
    Axes(Vec<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Sep,
    Num(f64),
    Op(String),
    Kw(String),
    Id(String),
    Eof,
}

/// Takes the comments away, unless one would take a part of the drawing with it.
fn strip_comments(src: &str, known: &HashSet<String>) -> Result<String, String> {
    let mut out = String::with_capacity(src.len());
    let mut names: Option<HashSet<String>> = None;
    for line in src.lines() {
        let Some(at) = [line.find('#'), line.find("//")].into_iter().flatten().min() else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let (kept, mark) = (&line[..at], if line[at..].starts_with('#') { "#" } else { "//" });
        let comment = &line[at + mark.len()..];
        let first = comment.split(';').next().unwrap_or("").trim_end();
        let after_value = !kept.trim().is_empty() && !kept.trim_end().ends_with(';');
        if mark == "//" && after_value && is_value(first, names.get_or_insert_with(|| names_of(src, known))) {
            return Err(format!(
                "'//{first}' starts a comment here, and there is no integer division: write floor(a / b). Put comments on a line of their own, with #."
            ));
        }
        if let Some(hidden) = comment.split(';').skip(1).find(|s| assigned_name(s).is_some()) {
            return Err(format!(
                "The comment '{mark}{first}' runs to the end of the line and hides '{}'. Put it on a line of its own, or take it out.",
                hidden.trim()
            ));
        }
        out.push_str(kept);
        out.push('\n');
    }
    Ok(out)
}

/// The name of `name = ...`, when a piece of the program is that.
fn assigned_name(piece: &str) -> Option<&str> {
    let piece = piece.trim_start();
    let end = piece.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(piece.len());
    let (name, rest) = piece.split_at(end);
    let rest = rest.trim_start();
    let starts_well = name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    (starts_well && rest.starts_with('=') && !rest.starts_with("==")).then_some(name)
}

fn names_of(src: &str, known: &HashSet<String>) -> HashSet<String> {
    let own = src.split([';', '\n', ',']).filter_map(assigned_name);
    own.chain(["x", "y", "aspect", "pi", "tau", "e"]).map(str::to_ascii_lowercase).chain(known.iter().map(|k| k.to_ascii_lowercase())).collect()
}

/// `0.1` and `(a + b)` are what a division takes. `warm light` is a comment.
fn is_value(text: &str, names: &HashSet<String>) -> bool {
    let Ok(toks) = lex(text) else { return false };
    let mut parser = Parser::new(toks, names.clone());
    matches!(parser.parse_all().as_deref(), Ok([Stmt { target: None, .. }]))
}

fn tokenize(src: &str, known: &HashSet<String>) -> Result<Vec<Tok>, String> {
    if src.len() > MAX_CODE_LEN {
        return Err(format!("Canvas DSL exceeds {MAX_CODE_LEN} bytes."));
    }
    lex(&strip_comments(src, known)?)
}

fn lex(cleaned: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = cleaned.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut toks = Vec::new();

    while i < n {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == ';' || c == '\n' {
            while i < n && (chars[i] == ';' || chars[i] == '\n') {
                i += 1;
            }
            toks.push(Tok::Sep);
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            let start = i;
            let mut has_dot = false;
            while i < n && (chars[i].is_ascii_digit() || (chars[i] == '.' && !has_dot)) {
                if chars[i] == '.' {
                    has_dot = true;
                }
                i += 1;
            }
            if i < n && (chars[i] == 'e' || chars[i] == 'E') {
                i += 1;
                if i < n && (chars[i] == '+' || chars[i] == '-') {
                    i += 1;
                }
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let s: String = chars[start..i].iter().collect();
            let v = s.parse::<f64>().map_err(|_| format!("Invalid number '{s}'."))?;
            toks.push(Tok::Num(v));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let low = s.to_ascii_lowercase();
            if matches!(low.as_str(), "and" | "or" | "not") {
                toks.push(Tok::Kw(low));
            } else {
                toks.push(Tok::Id(s));
            }
        } else {
            let two = if i + 1 < n {
                Some(format!("{}{}", c, chars[i + 1]))
            } else {
                None
            };
            if let Some(op2) = two.filter(|s| matches!(s.as_str(), "**" | "==" | "!=" | "<=" | ">=")) {
                toks.push(Tok::Op(op2));
                i += 2;
            } else if matches!(
                c,
                '+' | '-' | '*' | '/' | '%' | '<' | '>' | '(' | ')' | ',' | '=' | '?' | ':'
            ) {
                toks.push(Tok::Op(c.to_string()));
                i += 1;
            } else {
                let words = if matches!(c, '"' | '\'' | '[' | '{') { " The code draws only shapes: put every text in the 'labels' field of the command." } else { "" };
                return Err(format!("Unexpected character '{c}' in canvas DSL.{words}"));
            }
        }
        if toks.len() > MAX_TOKENS {
            return Err(format!("Canvas DSL token limit ({MAX_TOKENS}) exceeded."));
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
    slots: HashMap<String, usize>,
    next_slot: usize,
    /// Values that come from the engine, where `M` and `m` are two names.
    known: HashSet<String>,
    /// The names that the program has given a value so far, with their first spelling.
    assigned: HashMap<String, String>,
    /// Names given a value in two spellings, such as a circle `B` and the blue `b`. Each one is its own name.
    twice: HashSet<String>,
    used: HashSet<usize>,
    /// Shapes with too few or too many values, told all at once: a model has only a few rounds to correct itself.
    miscounted: Vec<String>,
}

impl Parser {
    fn new(toks: Vec<Tok>, known: HashSet<String>) -> Self {
        let mut slots = HashMap::new();
        slots.insert("x".into(), SLOT_X);
        slots.insert("y".into(), SLOT_Y);
        slots.insert("aspect".into(), SLOT_ASPECT);
        slots.insert("r".into(), SLOT_R);
        slots.insert("g".into(), SLOT_G);
        slots.insert("b".into(), SLOT_B);
        // Only a drawing that sets `alpha` is transparent. `a` is a plain name: an angle, an amplitude or an
        // acceleration of the engine, and as transparency it made those drawings vanish.
        let sets_alpha = toks.windows(2).any(|t| {
            matches!((&t[0], &t[1]), (Tok::Id(name), Tok::Op(op))
                if op == "=" && name.eq_ignore_ascii_case("alpha"))
        });
        if sets_alpha {
            slots.insert("alpha".into(), SLOT_A);
        }
        let given = toks.windows(2).filter_map(|t| match (&t[0], &t[1]) {
            (Tok::Id(name), Tok::Op(op)) if op == "=" => Some(name.as_str()),
            _ => None,
        });
        let mut spelling: HashMap<String, &str> = HashMap::new();
        let twice = given.filter(|name| *spelling.entry(name.to_ascii_lowercase()).or_insert(name) != *name).map(str::to_ascii_lowercase).collect();
        Self {
            pos: 0,
            depth: 0,
            slots,
            next_slot: 7,
            known,
            assigned: HashMap::new(),
            twice,
            used: HashSet::new(),
            miscounted: Vec::new(),
            toks,
        }
    }

    /// The engine's names are case-sensitive. The canvas's own (`x`, `R`, `Glow`...) are not, unless the program has both.
    fn key(&self, name: &str) -> String {
        let low = name.to_ascii_lowercase();
        if self.known.contains(name) || self.twice.contains(&low) { name.to_string() } else { low }
    }

    fn slot_for(&mut self, name: &str) -> Result<usize, String> {
        let key = self.key(name);
        if matches!(name.to_ascii_lowercase().as_str(), "__proto__" | "prototype" | "constructor") {
            return Err(format!("Forbidden identifier '{name}'."));
        }
        if let Some(&idx) = self.slots.get(&key) {
            return Ok(idx);
        }
        let idx = self.next_slot;
        self.next_slot += 1;
        self.slots.insert(key, idx);
        Ok(idx)
    }

    /// A name that is read. One with no value yet was a 0, and the drawing came out without that part.
    fn read(&mut self, name: &str) -> Result<Expr, String> {
        let key = self.key(name);
        let from_engine = || self.known.contains(name) || self.known.iter().filter(|k| k.eq_ignore_ascii_case(name)).count() == 1;
        // `tau` as a time constant, or `e` as a charge, is the value that it was given.
        if self.assigned.contains_key(&key) || matches!(key.as_str(), "x" | "y" | "aspect") || from_engine() {
            let slot = self.slot_for(name)?;
            self.used.insert(slot);
            return Ok(Expr::Var(slot));
        }
        match key.as_str() {
            "pi" => Ok(Expr::Num(std::f64::consts::PI)),
            "tau" => Ok(Expr::Num(std::f64::consts::TAU)),
            "e" => Ok(Expr::Num(std::f64::consts::E)),
            _ => {
                let mut there: Vec<&str> = self.assigned.values().map(String::as_str).chain(self.known.iter().map(String::as_str)).collect();
                there.sort_unstable();
                there.dedup();
                there.truncate(16);
                let there = if there.is_empty() { String::new() } else { format!(" So far there are {}.", there.join(", ")) };
                Err(format!("'{name}' has no value yet. Write {name} = ... before you use it, or calculate it before the drawing.{there}"))
            }
        }
    }

    fn assign(&mut self, name: &str) -> Result<usize, String> {
        let slot = self.slot_for(name)?;
        self.assigned.entry(self.key(name)).or_insert_with(|| name.to_string());
        Ok(slot)
    }

    /// A color with a part missing was filled with whatever the program calculated last.
    fn check_colors(&self) -> Result<bool, String> {
        let set: Vec<&String> = ["r", "g", "b"].iter().filter_map(|c| self.assigned.get(*c)).collect();
        let missing: Vec<&str> = ["r", "g", "b"].into_iter().filter(|c| !self.assigned.contains_key(*c)).collect();
        if !missing.is_empty() && (!set.is_empty() || self.assigned.contains_key("alpha")) {
            return Err(format!(
                "A color needs r, g and b. Still without a value: {}. Make them with what you calculated, or 0. If r is a radius, call it rad.",
                missing.join(", ")
            ));
        }
        let capital = |name: &String| name.starts_with(|c: char| c.is_ascii_uppercase());
        if set.iter().any(|n| capital(n)) && !set.iter().all(|n| capital(n)) {
            return Err("R, G and B are the same as r, g and b, the color. Give other names to a radius or a constant.".into());
        }
        Ok(missing.is_empty())
    }

    fn peek(&self, offset: usize) -> &Tok {
        self.toks.get(self.pos + offset).unwrap_or(&Tok::Eof)
    }

    fn eat(&mut self) -> Tok {
        let t = self.peek(0).clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect_op(&mut self, expected: &str) -> Result<(), String> {
        match self.eat() {
            Tok::Op(ref s) if s == expected => Ok(()),
            other => Err(format!("Expected '{expected}', found {other:?}.")),
        }
    }

    fn is_decl_kw(s: &str) -> bool {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "let" | "var" | "const" | "float" | "double"
        )
    }

    fn is_assign_start(&self) -> bool {
        let direct = matches!((self.peek(0), self.peek(1)), (Tok::Id(_), Tok::Op(op)) if op == "=");
        let with_kw = matches!(
            (self.peek(0), self.peek(1), self.peek(2)),
            (Tok::Id(kw), Tok::Id(_), Tok::Op(op)) if Self::is_decl_kw(kw) && op == "="
        );
        direct || with_kw
    }

    fn parse_all(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while matches!(self.peek(0), Tok::Sep) {
            self.eat();
        }
        while !matches!(self.peek(0), Tok::Eof) {
            if stmts.len() >= MAX_STMTS {
                return Err(format!("Too many canvas statements (max {MAX_STMTS})."));
            }
            stmts.push(self.parse_stmt()?);
            if matches!(self.peek(0), Tok::Sep)
                || matches!(self.peek(0), Tok::Op(op) if op == ",")
            {
                while matches!(self.peek(0), Tok::Sep)
                    || matches!(self.peek(0), Tok::Op(op) if op == ",")
                {
                    self.eat();
                }
            } else if self.is_assign_start() {
                continue;
            } else if !matches!(self.peek(0), Tok::Eof) {
                return Err(format!("Expected ';' in canvas DSL near {:?}.", self.peek(0)));
            }
        }
        if stmts.is_empty() {
            return Err("Canvas DSL contains no statements.".into());
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        if let (Tok::Id(kw), Tok::Id(_), Tok::Op(op)) = (self.peek(0), self.peek(1), self.peek(2)) {
            if Self::is_decl_kw(kw) && op == "=" {
                self.eat();
            }
        }
        if let (Tok::Id(name), Tok::Op(op)) = (self.peek(0).clone(), self.peek(1).clone()) {
            if op == "=" {
                self.eat();
                self.eat();
                let expr = self.parse_ternary()?;
                return Ok(Stmt { target: Some(self.assign(&name)?), expr });
            }
        }
        Ok(Stmt {
            target: None,
            expr: self.parse_ternary()?,
        })
    }

    fn parse_ternary(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err(format!("Canvas nesting depth limit ({MAX_DEPTH}) exceeded."));
        }
        let res = (|| {
            let cond = self.parse_or()?;
            if matches!(self.peek(0), Tok::Op(op) if op == "?") {
                self.eat();
                let tr = self.parse_ternary()?;
                self.expect_op(":")?;
                let fl = self.parse_ternary()?;
                return Ok(Expr::Ter(TerOp::Cond, Box::new(cond), Box::new(tr), Box::new(fl)));
            }
            Ok(cond)
        })();
        self.depth -= 1;
        res
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_and()?;
        while matches!(self.peek(0), Tok::Kw(k) if k == "or") {
            self.eat();
            let rhs = self.parse_and()?;
            node = Expr::Bin(BinOp::Or, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_not()?;
        while matches!(self.peek(0), Tok::Kw(k) if k == "and") {
            self.eat();
            let rhs = self.parse_not()?;
            node = Expr::Bin(BinOp::And, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    /// As in Python, `not rad < 0.5` denies the whole comparison.
    fn parse_not(&mut self) -> Result<Expr, String> {
        if !matches!(self.peek(0), Tok::Kw(k) if k == "not") {
            return self.parse_cmp();
        }
        self.eat();
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("Canvas nesting depth limit ({MAX_DEPTH}) exceeded."));
        }
        let denied = self.parse_not()?;
        self.depth -= 1;
        Ok(Expr::Un(UnOp::Not, Box::new(denied)))
    }

    /// As in Python, `0.3 < rad < 0.5` is `0.3 < rad and rad < 0.5`.
    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_add()?;
        let mut node: Option<Expr> = None;
        loop {
            let op = match self.peek(0) {
                Tok::Op(s) if s == "==" => BinOp::Eq,
                Tok::Op(s) if s == "!=" => BinOp::Ne,
                Tok::Op(s) if s == "<" => BinOp::Lt,
                Tok::Op(s) if s == ">" => BinOp::Gt,
                Tok::Op(s) if s == "<=" => BinOp::Le,
                Tok::Op(s) if s == ">=" => BinOp::Ge,
                _ => break,
            };
            self.eat();
            let right = self.parse_add()?;
            let step = Expr::Bin(op, Box::new(left), Box::new(right.clone()));
            node = Some(match node {
                None => step,
                Some(before) => Expr::Bin(BinOp::And, Box::new(before), Box::new(step)),
            });
            left = right;
        }
        Ok(node.unwrap_or(left))
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_mul()?;
        loop {
            let op = match self.peek(0) {
                Tok::Op(s) if s == "+" => BinOp::Add,
                Tok::Op(s) if s == "-" => BinOp::Sub,
                _ => break,
            };
            self.eat();
            let rhs = self.parse_mul()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_unary()?;
        loop {
            let op = match self.peek(0) {
                Tok::Op(s) if s == "*" => BinOp::Mul,
                Tok::Op(s) if s == "/" => BinOp::Div,
                Tok::Op(s) if s == "%" => BinOp::Mod,
                _ => break,
            };
            self.eat();
            let rhs = self.parse_unary()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err(format!("Canvas nesting depth limit ({MAX_DEPTH}) exceeded."));
        }
        let res = match self.peek(0) {
            Tok::Op(s) if s == "-" => {
                self.eat();
                Ok(Expr::Un(UnOp::Neg, Box::new(self.parse_unary()?)))
            }
            Tok::Op(s) if s == "+" => {
                self.eat();
                self.parse_unary()
            }
            _ => self.parse_pow(),
        };
        self.depth -= 1;
        res
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let base = self.parse_prim()?;
        if matches!(self.peek(0), Tok::Op(s) if s == "**") {
            self.eat();
            let exp = self.parse_unary()?;
            return Ok(Expr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn parse_prim(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err(format!("Canvas nesting depth limit ({MAX_DEPTH}) exceeded."));
        }
        let res = (|| {
            match self.eat() {
                Tok::Num(v) => Ok(Expr::Num(v)),
                Tok::Op(ref s) if s == "(" => {
                    let inner = self.parse_ternary()?;
                    self.expect_op(")")?;
                    Ok(inner)
                }
                Tok::Id(name) => {
                    let low = name.to_ascii_lowercase();
                    if matches!(low.as_str(), "__proto__" | "prototype" | "constructor") {
                        return Err(format!("Forbidden identifier '{name}'."));
                    }
                    if matches!(self.peek(0), Tok::Op(s) if s == "(") {
                        self.eat();
                        let mut args = Vec::new();
                        if !matches!(self.peek(0), Tok::Op(s) if s == ")") {
                            args.push(self.parse_ternary()?);
                            while matches!(self.peek(0), Tok::Op(s) if s == ",") {
                                self.eat();
                                args.push(self.parse_ternary()?);
                            }
                        }
                        self.expect_op(")")?;
                        return self.build_call(&low, args);
                    }
                    self.read(&name)
                }
                other => Err(format!("Unexpected token {other:?} in canvas DSL.")),
            }
        })();
        self.depth -= 1;
        res
    }

    fn build_call(&mut self, name: &str, mut args: Vec<Expr>) -> Result<Expr, String> {
        if args.len() == 1 {
            let un = match name {
                "sqrt" => Some(UnOp::Sqrt),
                "sin" => Some(UnOp::Sin),
                "cos" => Some(UnOp::Cos),
                "tan" => Some(UnOp::Tan),
                "exp" => Some(UnOp::Exp),
                "log" => Some(UnOp::Log),
                "abs" => Some(UnOp::Abs),
                "inv" => Some(UnOp::Inv),
                "floor" => Some(UnOp::Floor),
                "ceil" => Some(UnOp::Ceil),
                "round" => Some(UnOp::Round),
                "fract" => Some(UnOp::Fract),
                "sign" => Some(UnOp::Sign),
                _ => None,
            };
            if let Some(op) = un {
                return Ok(Expr::Un(op, Box::new(args.remove(0))));
            }
        }
        if args.len() == 2 {
            let bin = match name {
                "pow" => Some(BinOp::Pow),
                "atan2" => Some(BinOp::Atan2),
                "mod" => Some(BinOp::Mod),
                "step" => Some(BinOp::Step),
                "hypot" | "length" => Some(BinOp::Hypot),
                "noise" => Some(BinOp::Noise),
                "fbm" => Some(BinOp::Fbm),
                _ => None,
            };
            if let Some(op) = bin {
                let a = args.remove(0);
                let b = args.remove(0);
                return Ok(Expr::Bin(op, Box::new(a), Box::new(b)));
            }
        }
        if matches!(name, "min" | "max") && args.len() >= 2 {
            let op = if name == "min" { BinOp::Min } else { BinOp::Max };
            let mut it = args.into_iter();
            let mut acc = it.next().unwrap();
            for next in it {
                acc = Expr::Bin(op, Box::new(acc), Box::new(next));
            }
            return Ok(acc);
        }
        if args.len() == 3 {
            let ter = match name {
                "clamp" => Some(TerOp::Clamp),
                "mix" => Some(TerOp::Mix),
                "smoothstep" => Some(TerOp::Smoothstep),
                _ => None,
            };
            if let Some(op) = ter {
                let a = args.remove(0);
                let b = args.remove(0);
                let c = args.remove(0);
                return Ok(Expr::Ter(op, Box::new(a), Box::new(b), Box::new(c)));
            }
        }
        match name {
            "circle" if args.len() == 5 => Ok(Expr::Circle(args)),
            "ring" if args.len() == 6 => Ok(Expr::Ring(args)),
            "rect" if args.len() == 6 => Ok(Expr::Rect(args)),
            "line" if args.len() == 7 => Ok(Expr::Line(args)),
            "ellipse" if args.len() == 6 => Ok(Expr::Ellipse(args)),
            "arrow" if args.len() == 7 => Ok(Expr::Arrow(args)),
            "tri" if args.len() == 8 => Ok(Expr::Tri(args)),
            "grid" if args.len() == 4 => Ok(Expr::Grid(args)),
            "axes" if args.len() == 3 => Ok(Expr::Axes(args)),
            _ => {
                const FORMS: &[&str] = &[
                    "circle(x,y,cx,cy,r)", "ring(x,y,cx,cy,r,w)", "rect(x,y,cx,cy,hw,hh)", "ellipse(x,y,cx,cy,rx,ry)", "line(x,y,x1,y1,x2,y2,w)",
                    "arrow(x,y,x1,y1,x2,y2,w)", "tri(x,y,x1,y1,x2,y2,x3,y3)", "grid(x,y,step,w)", "axes(x,y,w)",
                ];
                let Some(form) = FORMS.iter().find(|f| f.split('(').next() == Some(name)) else {
                    return Err(format!("There is no canvas function '{name}' with {} values. The shapes are {}.", args.len(), FORMS.join(", ")));
                };
                let wrong = format!("'{name}' has {} values, and it takes {form}.", args.len());
                if !self.miscounted.contains(&wrong) {
                    self.miscounted.push(wrong);
                }
                Ok(Expr::Num(0.0))
            }
        }
    }
}

#[inline]
fn hash2d(ix: i64, iy: i64) -> f64 {
    let mut n = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    n = (n ^ (n >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    n ^= n >> 31;
    ((n >> 11) as f64) / ((1u64 << 53) as f64)
}

#[inline]
fn value_noise_2d(x: f64, y: f64) -> f64 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let x0 = ix as i64;
    let y0 = iy as i64;
    let a = hash2d(x0, y0);
    let b = hash2d(x0 + 1, y0);
    let c = hash2d(x0, y0 + 1);
    let d = hash2d(x0 + 1, y0 + 1);
    let top = a + (b - a) * u;
    let bot = c + (d - c) * u;
    top + (bot - top) * v
}

#[inline]
fn fbm_2d(mut x: f64, mut y: f64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..4 {
        sum += amp * value_noise_2d(x, y);
        norm += amp;
        x = x * 2.03 + 11.7;
        y = y * 2.03 - 7.3;
        amp *= 0.5;
    }
    sum / norm
}

#[inline]
fn seg_dist(x: f64, y: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let vx = x2 - x1;
    let vy = y2 - y1;
    let len2 = (vx * vx + vy * vy).max(1e-12);
    let t = (((x - x1) * vx + (y - y1) * vy) / len2).clamp(0.0, 1.0);
    (x - (x1 + t * vx)).hypot(y - (y1 + t * vy))
}

#[inline]
fn tri_mask(x: f64, y: f64, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) -> f64 {
    let d1 = seg_dist(x, y, x1, y1, x2, y2);
    let d2 = seg_dist(x, y, x2, y2, x3, y3);
    let d3 = seg_dist(x, y, x3, y3, x1, y1);
    let d = d1.min(d2).min(d3);
    let c1 = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
    let c2 = (x3 - x2) * (y - y2) - (y3 - y2) * (x - x2);
    let c3 = (x1 - x3) * (y - y3) - (y1 - y3) * (x - x3);
    let inside = (c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0) || (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0);
    let sd = if inside { -d } else { d };
    smoothstep_f64(0.012, -0.004, sd)
}

#[inline]
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let d = if (e1 - e0).abs() < 1e-15 { 1e-15 } else { e1 - e0 };
    let t = ((x - e0) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What happened in a pixel that its color alone does not tell.
const ODD_ROOT: u8 = 1;
const ODD_LOG: u8 = 2;
const ODD_CLAMP: u8 = 4;
const ODD_VALUE: u8 = 8;
const MET_EQUAL: u8 = 16;

#[inline]
fn eval_expr(expr: &Expr, env: &[f64], odd: &mut u8) -> f64 {
    match expr {
        Expr::Num(v) => *v,
        Expr::Var(slot) => env[*slot],
        Expr::Un(op, a) => {
            let v = eval_expr(a, env, odd);
            match op {
                UnOp::Neg => -v,
                UnOp::Not => if v == 0.0 { 1.0 } else { 0.0 },
                UnOp::Abs => v.abs(),
                UnOp::Sqrt => {
                    // A hair below 0 is rounding.
                    *odd |= if v < -1e-9 { ODD_ROOT } else { 0 };
                    v.max(0.0).sqrt()
                }
                UnOp::Sin => v.sin(),
                UnOp::Cos => v.cos(),
                UnOp::Tan => v.tan(),
                UnOp::Exp => v.clamp(-80.0, 80.0).exp(),
                UnOp::Log => {
                    *odd |= if v <= 0.0 { ODD_LOG } else { 0 };
                    v.max(1e-15).ln()
                }
                UnOp::Inv => 1.0 / if v == 0.0 { 1e-15 } else { v },
                UnOp::Floor => v.floor(),
                UnOp::Ceil => v.ceil(),
                UnOp::Round => v.round(),
                UnOp::Fract => v - v.floor(),
                UnOp::Sign => if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 },
            }
        }
        Expr::Bin(op, a, b) => {
            let av = eval_expr(a, env, odd);
            let bv = eval_expr(b, env, odd);
            match op {
                BinOp::Add => av + bv,
                BinOp::Sub => av - bv,
                BinOp::Mul => av * bv,
                BinOp::Div => av / if bv == 0.0 { 1e-15 } else { bv },
                BinOp::Mod => {
                    let d = if bv == 0.0 { 1e-15 } else { bv };
                    av - d * (av / d).floor()
                }
                BinOp::Pow => {
                    if bv.trunc() == bv {
                        av.powf(bv)
                    } else {
                        *odd |= if av < -1e-9 { ODD_ROOT } else { 0 };
                        av.max(0.0).powf(bv)
                    }
                }
                BinOp::Lt => if av < bv { 1.0 } else { 0.0 },
                BinOp::Gt => if av > bv { 1.0 } else { 0.0 },
                BinOp::Le => if av <= bv { 1.0 } else { 0.0 },
                BinOp::Ge => if av >= bv { 1.0 } else { 0.0 },
                BinOp::Eq => {
                    let met = (av - bv).abs() <= 1e-9;
                    *odd |= if met { MET_EQUAL } else { 0 };
                    f64::from(u8::from(met))
                }
                BinOp::Ne => if (av - bv).abs() > 1e-9 { 1.0 } else { 0.0 },
                BinOp::And => if av != 0.0 && bv != 0.0 { 1.0 } else { 0.0 },
                BinOp::Or => if av != 0.0 || bv != 0.0 { 1.0 } else { 0.0 },
                BinOp::Min => av.min(bv),
                BinOp::Max => av.max(bv),
                BinOp::Atan2 => av.atan2(bv),
                BinOp::Step => if bv >= av { 1.0 } else { 0.0 },
                BinOp::Hypot => av.hypot(bv),
                BinOp::Noise => value_noise_2d(av, bv),
                BinOp::Fbm => fbm_2d(av, bv),
            }
        }
        Expr::Ter(op, a, b, c) => match op {
            TerOp::Cond => {
                if eval_expr(a, env, odd) != 0.0 {
                    eval_expr(b, env, odd)
                } else {
                    eval_expr(c, env, odd)
                }
            }
            TerOp::Clamp => {
                let av = eval_expr(a, env, odd);
                let lo = eval_expr(b, env, odd);
                let hi = eval_expr(c, env, odd);
                *odd |= if lo > hi { ODD_CLAMP } else { 0 };
                av.max(lo).min(hi)
            }
            TerOp::Mix => {
                let av = eval_expr(a, env, odd);
                let bv = eval_expr(b, env, odd);
                let tv = eval_expr(c, env, odd);
                av * (1.0 - tv) + bv * tv
            }
            TerOp::Smoothstep => {
                let e0 = eval_expr(a, env, odd);
                let e1 = eval_expr(b, env, odd);
                let xv = eval_expr(c, env, odd);
                smoothstep_f64(e0, e1, xv)
            }
        },
        Expr::Circle(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let cx = eval_expr(&args[2], env, odd);
            let cy = eval_expr(&args[3], env, odd);
            let rad = eval_expr(&args[4], env, odd).abs();
            let d = (x - cx).hypot(y - cy);
            smoothstep_f64(rad + 0.012, (rad - 0.004).max(0.0), d)
        }
        Expr::Ring(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let cx = eval_expr(&args[2], env, odd);
            let cy = eval_expr(&args[3], env, odd);
            let rad = eval_expr(&args[4], env, odd).abs();
            let w = eval_expr(&args[5], env, odd).abs().max(0.002);
            let d = ((x - cx).hypot(y - cy) - rad).abs();
            (-((d / w) * (d / w)).min(80.0)).exp()
        }
        Expr::Rect(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let cx = eval_expr(&args[2], env, odd);
            let cy = eval_expr(&args[3], env, odd);
            let hw = eval_expr(&args[4], env, odd).abs();
            let hh = eval_expr(&args[5], env, odd).abs();
            let dx = (x - cx).abs() - hw;
            let dy = (y - cy).abs() - hh;
            let sd = dx.max(dy);
            smoothstep_f64(0.012, -0.004, sd)
        }
        Expr::Line(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let x1 = eval_expr(&args[2], env, odd);
            let y1 = eval_expr(&args[3], env, odd);
            let x2 = eval_expr(&args[4], env, odd);
            let y2 = eval_expr(&args[5], env, odd);
            let hw = eval_expr(&args[6], env, odd).abs().max(0.002);
            let d = seg_dist(x, y, x1, y1, x2, y2);
            smoothstep_f64(hw + 0.008, (hw - 0.004).max(0.0), d)
        }
        Expr::Ellipse(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let cx = eval_expr(&args[2], env, odd);
            let cy = eval_expr(&args[3], env, odd);
            let rx = eval_expr(&args[4], env, odd).abs().max(1e-4);
            let ry = eval_expr(&args[5], env, odd).abs().max(1e-4);
            let nx = (x - cx) / rx;
            let ny = (y - cy) / ry;
            let d = (nx.hypot(ny) - 1.0) * rx.min(ry);
            smoothstep_f64(0.012, -0.004, d)
        }
        Expr::Arrow(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let x1 = eval_expr(&args[2], env, odd);
            let y1 = eval_expr(&args[3], env, odd);
            let x2 = eval_expr(&args[4], env, odd);
            let y2 = eval_expr(&args[5], env, odd);
            let hw = eval_expr(&args[6], env, odd).abs().max(0.002);
            let dx = x2 - x1;
            let dy = y2 - y1;
            let len = dx.hypot(dy).max(1e-6);
            let ux = dx / len;
            let uy = dy / len;
            let head_len = (hw * 4.5).min(len * 0.45);
            let head_hw = hw * 2.6;
            let bx = x2 - ux * head_len;
            let by = y2 - uy * head_len;
            let shaft_d = seg_dist(x, y, x1, y1, bx, by);
            let shaft = smoothstep_f64(hw + 0.008, (hw - 0.004).max(0.0), shaft_d);
            let px = -uy * head_hw;
            let py = ux * head_hw;
            let head = tri_mask(x, y, x2, y2, bx + px, by + py, bx - px, by - py);
            shaft.max(head)
        }
        Expr::Tri(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let x1 = eval_expr(&args[2], env, odd);
            let y1 = eval_expr(&args[3], env, odd);
            let x2 = eval_expr(&args[4], env, odd);
            let y2 = eval_expr(&args[5], env, odd);
            let x3 = eval_expr(&args[6], env, odd);
            let y3 = eval_expr(&args[7], env, odd);
            tri_mask(x, y, x1, y1, x2, y2, x3, y3)
        }
        Expr::Grid(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let step = eval_expr(&args[2], env, odd).abs().max(0.02);
            let w = eval_expr(&args[3], env, odd).abs().max(0.002);
            let gx = ((x / step + 0.5).fract().abs() - 0.5).abs() * step;
            let gy = ((y / step + 0.5).fract().abs() - 0.5).abs() * step;
            let d = gx.min(gy);
            smoothstep_f64(w + 0.005, (w - 0.002).max(0.0), d)
        }
        Expr::Axes(args) => {
            let x = eval_expr(&args[0], env, odd);
            let y = eval_expr(&args[1], env, odd);
            let w = eval_expr(&args[2], env, odd).abs().max(0.002);
            let ax = smoothstep_f64(w + 0.006, (w - 0.002).max(0.0), x.abs().min(y.abs()));
            let tx = (((x / 0.25) + 0.5).fract().abs() - 0.5).abs() * 0.25;
            let ty = (((y / 0.25) + 0.5).fract().abs() - 0.5).abs() * 0.25;
            let tick_x = if y.abs() < 0.032 {
                smoothstep_f64(w + 0.004, 0.0, tx)
            } else {
                0.0
            };
            let tick_y = if x.abs() < 0.032 {
                smoothstep_f64(w + 0.004, 0.0, ty)
            } else {
                0.0
            };
            ax.max(tick_x).max(tick_y)
        }
    }
}

#[inline]
fn to_u8(v: f64) -> u8 {
    if v.is_nan() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

#[cfg(test)]
pub fn compile_canvas_dsl(src: &str) -> Result<CompiledCanvas, String> {
    compile_with_names(src, HashSet::new())
}

fn compile_with_names(src: &str, known: HashSet<String>) -> Result<CompiledCanvas, String> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Err("Canvas DSL is empty.".into());
    }
    let toks = tokenize(trimmed, &known)?;
    let uses_equal = toks.iter().any(|t| matches!(t, Tok::Op(op) if op == "=="));
    let mut parser = Parser::new(toks, known);
    let parsed = parser.parse_all();
    if !parser.miscounted.is_empty() {
        return Err(parser.miscounted.join(" "));
    }
    let stmts = parsed?;
    let uses_alpha = stmts.iter().any(|s| s.target == Some(SLOT_A));
    let uses_color = parser.check_colors()?;
    let is_shape = |e: &Expr| {
        use Expr::{Arrow, Axes, Circle, Ellipse, Grid, Line, Rect, Ring, Tri};
        matches!(e, Circle(_) | Ring(_) | Rect(_) | Line(_) | Ellipse(_) | Arrow(_) | Tri(_) | Grid(_) | Axes(_))
    };
    // Without a color, the last value is the picture.
    let before_last = if uses_color { &stmts[..] } else { &stmts[..stmts.len() - 1] };
    let hidden: HashSet<usize> =
        before_last.iter().filter(|s| is_shape(&s.expr)).filter_map(|s| s.target).filter(|slot| *slot > SLOT_A && !parser.used.contains(slot)).collect();
    let mut unseen: Vec<String> =
        parser.assigned.iter().filter(|(key, _)| parser.slots.get(*key).is_some_and(|slot| hidden.contains(slot))).map(|(_, name)| name.clone()).collect();
    unseen.sort_unstable();
    Ok(CompiledCanvas {
        stmts,
        slot_names: parser.slots,
        num_slots: parser.next_slot,
        uses_alpha,
        uses_color,
        uses_equal,
        unseen,
        code_bytes: trimmed.len(),
    })
}

fn render_canvas_inner(
    compiled: &CompiledCanvas,
    width: u32,
    height: u32,
    extra_vars: &HashMap<String, f64>,
    labels: &[CanvasLabel],
) -> CanvasRender {
    let t0 = Instant::now();
    let w = width.max(2) as usize;
    let h = height.max(2) as usize;
    let aspect = w as f64 / h as f64;

    let mut base_env = vec![0.0_f64; compiled.num_slots];
    base_env[SLOT_ASPECT] = aspect;
    for (k, &v) in extra_vars {
        // A name typed in the wrong case still works when only one value could be meant.
        let only = extra_vars.keys().filter(|other| other.eq_ignore_ascii_case(k)).count() == 1;
        let slot = compiled.slot_names.get(k);
        if let Some(&slot) = slot.or_else(|| compiled.slot_names.get(&k.to_ascii_lowercase()).filter(|_| only)) {
            // x, y and aspect are the place of the pixel. A radius r is there until the program sets the red.
            if slot >= SLOT_R && v.is_finite() {
                base_env[slot] = v;
            }
        }
    }

    let rows: Vec<(Vec<u8>, Vec<u8>, Seen)> = (0..h)
        .into_par_iter()
        .map(|py| {
            let mut env = base_env.clone();
            let y = -1.0 + (2.0 * py as f64) / ((h - 1) as f64);
            let mut row_rgba = Vec::with_capacity(w * 4);
            let mut row_rgb = Vec::with_capacity(w * 3);
            let mut seen = Seen::default();
            for px in 0..w {
                // `L = L / 2` starts from the same L in every pixel.
                env.copy_from_slice(&base_env);
                env[SLOT_X] = -aspect + (2.0 * aspect * px as f64) / ((w - 1) as f64);
                env[SLOT_Y] = y;
                let mut last = 0.0;
                let mut odd = 0;
                for stmt in &compiled.stmts {
                    last = eval_expr(&stmt.expr, &env, &mut odd);
                    if let Some(slot) = stmt.target {
                        env[slot] = last;
                    }
                }
                let color = if compiled.uses_color { [env[SLOT_R], env[SLOT_G], env[SLOT_B]] } else { [last; 3] };
                let alpha = if compiled.uses_alpha { env[SLOT_A] } else { 1.0 };
                odd |= if color.iter().chain([&alpha]).any(|v| v.is_nan()) { ODD_VALUE } else { 0 };
                seen.pixel(odd, color, alpha);
                let [r8, g8, b8] = color.map(to_u8);
                row_rgba.extend_from_slice(&[r8, g8, b8, to_u8(alpha)]);
                row_rgb.extend_from_slice(&[r8, g8, b8]);
            }
            (row_rgba, row_rgb, seen)
        })
        .collect();

    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut rgb = Vec::with_capacity(w * h * 3);
    let mut seen = Seen::default();
    for (r4, r3, row) in rows {
        rgba.extend_from_slice(&r4);
        rgb.extend_from_slice(&r3);
        seen.add(&row);
    }
    let warnings = warnings_of(compiled, &seen, &rgba, labels.is_empty());

    if !labels.is_empty() {
        stamp_labels(&mut rgba, &mut rgb, w, h, aspect, labels, compiled.uses_alpha);
    }

    let digest = if compiled.uses_alpha {
        Sha256::digest(&rgba)
    } else {
        Sha256::digest(&rgb)
    };
    let mut sha256 = String::with_capacity(64);
    for b in digest {
        sha256.push_str(&format!("{b:02x}"));
    }

    CanvasRender {
        width: w as u32,
        height: h as u32,
        rgba,
        rgb,
        has_alpha: compiled.uses_alpha,
        sha256,
        render_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        code_bytes: compiled.code_bytes,
        warnings,
    }
}

/// Pixels of each kind, for the warnings.
#[derive(Default)]
struct Seen {
    root: usize,
    log: usize,
    clamp: usize,
    no_value: usize,
    equal: usize,
    highest: f64,
    visible: usize,
}

impl Seen {
    fn pixel(&mut self, odd: u8, color: [f64; 3], alpha: f64) {
        let marks = [ODD_ROOT, ODD_LOG, ODD_CLAMP, ODD_VALUE, MET_EQUAL].map(|mark| usize::from(odd & mark != 0));
        for (n, mark) in [&mut self.root, &mut self.log, &mut self.clamp, &mut self.no_value, &mut self.equal].into_iter().zip(marks) {
            *n += mark;
        }
        self.highest = color.into_iter().fold(self.highest, f64::max);
        self.visible += usize::from(to_u8(alpha) > 0);
    }

    fn add(&mut self, row: &Seen) {
        self.root += row.root;
        self.log += row.log;
        self.clamp += row.clamp;
        self.no_value += row.no_value;
        self.equal += row.equal;
        self.highest = self.highest.max(row.highest);
        self.visible += row.visible;
    }
}

fn warnings_of(compiled: &CompiledCanvas, seen: &Seen, rgba: &[u8], bare: bool) -> Vec<String> {
    let pixels = rgba.len() / 4;
    let share = |n: usize| format!("{:.0}%", (100.0 * n as f64 / pixels as f64).max(1.0));
    let many = |n: usize| n * 100 > pixels;
    let mut out = Vec::new();
    if seen.no_value > 0 {
        out.push(format!("The color is not a number in {} of the picture, drawn as 0.", share(seen.no_value)));
    }
    if seen.highest > 3.0 {
        out.push(format!("Colors go from 0 to 1, and this program goes up to {:.3}. All above 1 is drawn as 1.", seen.highest));
    }
    if compiled.uses_equal && seen.equal * 500 < pixels {
        out.push("An == is true in almost no pixel, because x and y move in steps. For a line use a width, as in abs(y) < 0.01.".into());
    }
    if many(seen.root) {
        out.push(format!("The root of a negative number was taken as 0 in {} of the picture.", share(seen.root)));
    }
    if many(seen.log) {
        out.push(format!("The log of 0 or less was taken as log(1e-15) in {} of the picture.", share(seen.log)));
    }
    if seen.clamp > 0 {
        out.push("A clamp has its lower limit above the upper one. The order is clamp(value, low, high).".into());
    }
    if !compiled.unseen.is_empty() {
        out.push(format!("{} can't be seen: no color uses it. Add every shape to r, g and b, as in r = clamp(A + B, 0, 1).", compiled.unseen.join(" and ")));
    }
    let unused = compiled.stmts.iter().enumerate().position(|(i, s)| s.target.is_none() && (compiled.uses_color || i + 1 < compiled.stmts.len()));
    if let Some(i) = unused {
        out.push(format!("Statement {} has no name, so its value is not used. Write name = value.", i + 1));
    }
    if seen.visible == 0 {
        out.push("alpha is 0 everywhere: nothing can be seen.".into());
    } else if bare && rgba.chunks_exact(4).all(|p| p == &rgba[..4]) {
        out.push(format!("The whole picture has one color, #{:02X}{:02X}{:02X}.", rgba[0], rgba[1], rgba[2]));
    }
    out
}

pub fn render_canvas_with_labels(
    src: &str,
    width: u32,
    height: u32,
    extra_vars: &HashMap<String, f64>,
    labels: &[CanvasLabel],
) -> Result<CanvasRender, String> {
    let compiled = compile_with_names(src, extra_vars.keys().cloned().collect())?;
    Ok(render_canvas_inner(&compiled, width, height, extra_vars, labels))
}

#[allow(dead_code)]
pub fn render_canvas_code(
    src: &str,
    width: u32,
    height: u32,
    extra_vars: &HashMap<String, f64>,
) -> Result<CanvasRender, String> {
    render_canvas_with_labels(src, width, height, extra_vars, &[])
}

fn parse_hex_rgb(hex: &str) -> (u8, u8, u8) {
    let h = hex.trim().trim_start_matches('#');
    if h.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&h[0..2], 16),
            u8::from_str_radix(&h[2..4], 16),
            u8::from_str_radix(&h[4..6], 16),
        ) {
            return (r, g, b);
        }
    }
    (226, 232, 240)
}

/// Crisp 5x7 deterministic bitmap font covering ASCII + scientific symbols (±, π, °, µ, Ω, τ, Δ, λ, →, ², ³, √).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' | '−' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '*' | '×' => [0b00000, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0b00000, 0b00100],
        '^' => [0b00100, 0b01010, 0b10001, 0b00000, 0b00000, 0b00000, 0b00000],
        '·' | '•' => [0b00000, 0b00000, 0b00100, 0b01110, 0b00100, 0b00000, 0b00000],
        '±' => [0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000, 0b11111],
        'Π' | 'π' => [0b00000, 0b11111, 0b01010, 0b01010, 0b01010, 0b01010, 0b10001],
        '°' => [0b00110, 0b01001, 0b00110, 0b00000, 0b00000, 0b00000, 0b00000],
        'Μ' | 'µ' | 'μ' => [0b00000, 0b10010, 0b10010, 0b10010, 0b11111, 0b10000, 0b10000],
        'Ω' => [0b01110, 0b10001, 0b10001, 0b10001, 0b01010, 0b01010, 0b11011],
        'Τ' | 'τ' => [0b00000, 0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00011],
        'Δ' => [0b00100, 0b00100, 0b01010, 0b01010, 0b10001, 0b10001, 0b11111],
        'Λ' | 'λ' => [0b01000, 0b00100, 0b00100, 0b01010, 0b01010, 0b10001, 0b10001],
        '→' => [0b00000, 0b00100, 0b00010, 0b11111, 0b00010, 0b00100, 0b00000],
        '²' => [0b01100, 0b00010, 0b00100, 0b01110, 0b00000, 0b00000, 0b00000],
        '³' => [0b01100, 0b00010, 0b00100, 0b00010, 0b01100, 0b00000, 0b00000],
        '√' => [0b00011, 0b00100, 0b00100, 0b10100, 0b01100, 0b00100, 0b00000],
        _ => [0b00000; 7],
    }
}

fn stamp_labels(
    rgba: &mut [u8],
    rgb: &mut [u8],
    w: usize,
    h: usize,
    aspect: f64,
    labels: &[CanvasLabel],
    has_alpha: bool,
) {
    let base_scale = (h as f64 / 270.0).max(0.5);
    for lbl in labels.iter().take(MAX_LABELS) {
        let text: Vec<char> = lbl.text.trim().chars().take(48).collect();
        if text.is_empty() || !lbl.x.is_finite() || !lbl.y.is_finite() {
            continue;
        }
        let px_scale = ((lbl.scale.clamp(0.6, 3.0) * base_scale).round() as usize).max(1);
        let glyph_h = 7 * px_scale;
        let adv = 6 * px_scale;
        let total_w = text.len() * adv - px_scale;
        let pad = 2 * px_scale;

        let cx = (((lbl.x + aspect) / (2.0 * aspect)) * (w as f64 - 1.0)).round() as isize;
        let cy = (((lbl.y + 1.0) / 2.0) * (h as f64 - 1.0)).round() as isize;
        let x0 = cx - (total_w as isize) / 2;
        let y0 = cy - (glyph_h as isize) / 2;

        // Translucent dark backing pill for crisp legibility over bright plots
        let bx0 = (x0 - pad as isize).max(0) as usize;
        let by0 = (y0 - pad as isize).max(0) as usize;
        let bx1 = ((x0 + total_w as isize + pad as isize).min(w as isize)).max(0) as usize;
        let by1 = ((y0 + glyph_h as isize + pad as isize).min(h as isize)).max(0) as usize;
        for py in by0..by1 {
            for px in bx0..bx1 {
                let i4 = (py * w + px) * 4;
                let i3 = (py * w + px) * 3;
                let nr = ((rgba[i4] as f64) * 0.35 + 10.0 * 0.65) as u8;
                let ng = ((rgba[i4 + 1] as f64) * 0.35 + 13.0 * 0.65) as u8;
                let nb = ((rgba[i4 + 2] as f64) * 0.35 + 18.0 * 0.65) as u8;
                rgba[i4] = nr;
                rgba[i4 + 1] = ng;
                rgba[i4 + 2] = nb;
                if has_alpha {
                    rgba[i4 + 3] = rgba[i4 + 3].max(210);
                }
                rgb[i3] = nr;
                rgb[i3 + 1] = ng;
                rgb[i3 + 2] = nb;
            }
        }

        let (cr, cg, cb) = parse_hex_rgb(&lbl.color);
        for (ci, &ch) in text.iter().enumerate() {
            let bits = glyph_5x7(ch);
            let gx = x0 + (ci * adv) as isize;
            for (row_idx, &row_bits) in bits.iter().enumerate() {
                for col_idx in 0..5 {
                    if (row_bits & (1 << (4 - col_idx))) != 0 {
                        for sy in 0..px_scale {
                            for sx in 0..px_scale {
                                let px = gx + (col_idx * px_scale + sx) as isize;
                                let py = y0 + (row_idx * px_scale + sy) as isize;
                                if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                                    let ux = px as usize;
                                    let uy = py as usize;
                                    let i4 = (uy * w + ux) * 4;
                                    let i3 = (uy * w + ux) * 3;
                                    rgba[i4] = cr;
                                    rgba[i4 + 1] = cg;
                                    rgba[i4 + 2] = cb;
                                    if has_alpha {
                                        rgba[i4 + 3] = 255;
                                    }
                                    rgb[i3] = cr;
                                    rgb[i3 + 1] = cg;
                                    rgb[i3 + 2] = cb;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| format!("PNG header error: {e}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("PNG encode error: {e}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_sha256_repeat() {
        let code = "d1=hypot(x+0.5,y); d2=hypot(x-0.5,y); w=0.5+0.25*(cos(20*d1)+cos(20*d2)); r=w; g=w*0.85; b=1-w";
        let empty = HashMap::new();
        let a = render_canvas_code(code, 160, 90, &empty).expect("first render");
        let b = render_canvas_code(code, 160, 90, &empty).expect("second render");
        assert_eq!(a.rgb, b.rgb);
        assert_eq!(a.sha256, b.sha256);
        assert_eq!(a.sha256.len(), 64);
    }

    #[test]
    fn test_algebraic_parity_and_extra_vars() {
        let code = "r = clamp((x + aspect) / (2 * aspect) * scale, 0, 1); g = clamp((y + 1) / 2, 0, 1); b = 0.25";
        let mut vars = HashMap::new();
        vars.insert("scale".into(), 0.5);
        let res = render_canvas_code(code, 5, 3, &vars).expect("render");
        assert_eq!(&res.rgb[0..3], &[0, 0, 64]);
        let last = (5 * 3 - 1) * 3;
        assert_eq!(&res.rgb[last..last + 3], &[128, 255, 64]);
    }

    #[test]
    fn test_glsl_idioms_and_separators() {
        let code = "float d1 = hypot(x, y); let c = (d1 < 0.4 ? 1 : 0), r = c, g = fract(d1*2) b = mod(d1, 0.5)";
        let res = render_canvas_code(code, 32, 18, &HashMap::new()).expect("parse & render");
        assert_eq!(res.rgba.len(), 32 * 18 * 4);
    }

    #[test]
    fn test_geometric_primitives() {
        let code = "c=circle(x,y,0,0,0.3); rg=ring(x,y,0,0,0.6,0.02); bx=rect(x,y,0.8,0,0.2,0.1); ln=line(x,y,-0.5,-0.5,0.5,0.5,0.03); r=c; g=bx; b=max(rg,ln)";
        let res = render_canvas_code(code, 161, 91, &HashMap::new()).expect("primitives");
        let center = (45 * 161 + 80) * 3;
        assert!(res.rgb[center] > 240, "expected circle at center, got {}", res.rgb[center]);
        assert!(res.rgb[center + 1] < 10, "expected rect 0 at center, got {}", res.rgb[center + 1]);
        assert!(res.rgb[center + 2] > 240, "expected line at center, got {}", res.rgb[center + 2]);
    }

    #[test]
    fn test_safety_bounds_and_nan_sanitization() {
        let deep = format!("r={}{}", "(".repeat(35), "1".to_string() + &")".repeat(35));
        assert!(compile_canvas_dsl(&deep).is_err());

        let many = (0..55).map(|i| format!("a{i}={i}")).collect::<Vec<_>>().join(";");
        assert!(compile_canvas_dsl(&many).is_err());

        assert!(compile_canvas_dsl("__proto__ = 1; r = 0; g = 0; b = 0").is_err());

        let unsafe_math = "r = 1 / 0; g = sqrt(-5); b = log(-1)";
        let res = render_canvas_code(unsafe_math, 8, 8, &HashMap::new()).expect("sanitized");
        assert_eq!(res.rgb.len(), 8 * 8 * 3);
    }

    #[test]
    fn test_png_encode_header() {
        let res = render_canvas_code("r=0.5; g=0.2; b=0.8", 8, 8, &HashMap::new()).expect("render");
        let bytes = encode_png_rgba(res.width, res.height, &res.rgba).expect("png");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn test_unary_and_ternary_depth_bounds() {
        let deep_unary = format!("r={}1", "-".repeat(60));
        assert!(compile_canvas_dsl(&deep_unary).is_err(), "deep unary chain must be rejected");
        let deep_ternary = format!("r={}1{}", "1?".repeat(40), ":0".repeat(40));
        assert!(compile_canvas_dsl(&deep_ternary).is_err(), "deep ternary chain must be rejected");
    }

    #[test]
    fn test_level2_primitives_ellipse_arrow_tri_grid_axes_noise() {
        let code = "\
            el=ellipse(x,y,-0.6,0,0.3,0.15);\
            ar=arrow(x,y,-0.4,0.4,0.4,0.4,0.03);\
            tr=tri(x,y,0,-0.4,-0.3,0.1,0.3,0.1);\
            gr=grid(x,y,0.5,0.01);\
            ax=axes(x,y,0.015);\
            ns=0.5*noise(x*4,y*4)+0.5*fbm(x*3,y*3);\
            r=clamp(el+ar+0.2*gr,0,1);\
            g=clamp(tr+ax,0,1);\
            b=clamp(ns,0,1)";
        let a = render_canvas_code(code, 161, 91, &HashMap::new()).expect("level2 render a");
        let b = render_canvas_code(code, 161, 91, &HashMap::new()).expect("level2 render b");
        assert_eq!(a.sha256, b.sha256, "noise/fbm and primitives must be 100% deterministic");
        // Center (80,45) -> (0,0) lies inside triangle AND on axes -> g > 200
        let center = (45 * 161 + 80) * 3;
        assert!(a.rgb[center + 1] > 200, "expected triangle/axes at center, got {}", a.rgb[center + 1]);
    }

    #[test]
    fn test_deterministic_labels_overlay_and_scaling() {
        let code = "r=0.05; g=0.07; b=0.10";
        let labels = vec![CanvasLabel {
            text: "L = 1.45 ± 0.004 m".into(),
            x: 0.0,
            y: 0.0,
            color: "#5EEAD4".into(),
            scale: 1.2,
        }];
        let base = render_canvas_with_labels(code, 240, 135, &HashMap::new(), &[]).expect("base");
        let lab1 = render_canvas_with_labels(code, 240, 135, &HashMap::new(), &labels).expect("lab1");
        let lab2 = render_canvas_with_labels(code, 240, 135, &HashMap::new(), &labels).expect("lab2");
        assert_eq!(lab1.sha256, lab2.sha256);
        assert_ne!(base.sha256, lab1.sha256, "label pixels must modify output deterministically");
        let big = render_canvas_with_labels(code, 480, 270, &HashMap::new(), &labels).expect("big");
        assert_eq!(big.width, 480);
    }

    #[test]
    #[ignore]
    fn render_level2_showcase() {
        let out_dir = std::env::var("CGRM_SHOWCASE_DIR").expect("set CGRM_SHOWCASE_DIR");
        let _ = std::fs::create_dir_all(&out_dir);

        let lbl = |text: &str, x: f64, y: f64, color: &str, scale: f64| CanvasLabel {
            text: text.into(),
            x,
            y,
            color: color.into(),
            scale,
        };

        // 1. Labeled RC Low-Pass Filter Circuit + Exact Exponential Charging Plot (tau_rc = 0.47s from CGRM-Sci)
        let mut rc_vars = HashMap::new();
        rc_vars.insert("tau_rc".into(), 0.47);
        let rc_code = "\
            g0=grid(x,y,0.2,0.004)*0.12;\
            w1=line(x,y,-1.44,-0.25,-1.14,-0.25,0.012);\
            res=rect(x,y,-0.90,-0.25,0.24,0.075);\
            res_in=rect(x,y,-0.90,-0.25,0.215,0.052);\
            res_b=clamp(res-res_in,0,1);\
            w2=line(x,y,-0.66,-0.25,-0.22,-0.25,0.012);\
            w3=line(x,y,-0.46,-0.25,-0.46,0.06,0.012);\
            c1=line(x,y,-0.62,0.06,-0.30,0.06,0.016);\
            c2=line(x,y,-0.62,0.16,-0.30,0.16,0.016);\
            w4=line(x,y,-0.46,0.16,-0.46,0.48,0.012);\
            gnd=clamp(line(x,y,-1.44,0.48,-0.22,0.48,0.012)+line(x,y,-0.58,0.54,-0.34,0.54,0.011)+line(x,y,-0.52,0.60,-0.40,0.60,0.010),0,1);\
            nodes=clamp(circle(x,y,-1.44,-0.25,0.032)+circle(x,y,-0.46,-0.25,0.028)+circle(x,y,-0.22,-0.25,0.032)+circle(x,y,-1.44,0.48,0.026),0,1);\
            wire=clamp(w1+w2+w3+w4+gnd,0,1);\
            cap=clamp(c1+c2,0,1);\
            ax=clamp(arrow(x,y,0.22,0.48,1.56,0.48,0.011)+arrow(x,y,0.22,0.48,0.22,-0.56,0.011),0,1);\
            t_val=max(0,(x-0.22)*2.0);\
            yc=0.48-0.84*(1-exp(-t_val/tau_rc));\
            in_plot=step(0.22,x)*step(x,1.52);\
            curve=exp(-pow((y-yc)/0.016,2))*in_plot;\
            asym=exp(-pow((y+0.36)/0.006,2))*in_plot*step(0.5,fract(x*10))*0.45;\
            t_x=0.22+tau_rc*0.5;\
            t_y=0.48-0.84*(1-exp(-1));\
            t_guide=clamp(line(x,y,t_x,0.48,t_x,t_y,0.005)+line(x,y,0.22,t_y,t_x,t_y,0.005),0,1)*0.55;\
            t_dot=circle(x,y,t_x,t_y,0.032);\
            r=clamp(0.04+g0*0.5+0.25*wire+0.95*res_b+0.22*cap+0.78*ax+0.08*curve+0.98*t_dot+0.85*t_guide+0.35*nodes+0.4*asym,0,1);\
            g=clamp(0.06+g0*0.8+0.72*wire+0.68*res_b+0.85*cap+0.84*ax+0.92*curve+0.75*t_dot+0.65*t_guide+0.92*nodes+0.55*asym,0,1);\
            b=clamp(0.10+g0*1.1+0.82*wire+0.22*res_b+0.98*cap+0.92*ax+0.65*curve+0.18*t_dot+0.22*t_guide+0.86*nodes+0.65*asym,0,1)";
        let rc_labels = vec![
            lbl("RC LOW-PASS FILTER + STEP RESPONSE", 0.0, -0.84, "#F4F6F9", 1.35),
            lbl("VIN", -1.44, -0.40, "#5EEAD4", 1.15),
            lbl("R = 4.7KΩ", -0.90, -0.42, "#FBBF24", 1.15),
            lbl("C = 100µF", -0.08, 0.11, "#38BDF8", 1.15),
            lbl("VOUT", -0.20, -0.40, "#5EEAD4", 1.15),
            lbl("GND (0V)", -0.46, 0.72, "#94A3B8", 1.0),
            lbl("VOUT / VIN", 0.44, -0.58, "#CBD5E1", 1.05),
            lbl("TIME T (S)", 1.36, 0.62, "#CBD5E1", 1.05),
            lbl("τ = 0.47S (63.2%)", 1.00, -0.05, "#FBBF24", 1.12),
            lbl("V(T) = 1 - E^(-T/τ)", 1.12, -0.46, "#34D399", 1.1),
            lbl("CGRM-SCI + CANVAS F64", 0.0, 0.88, "#64748B", 0.95),
        ];

        // 2. Simple Pendulum Free-Body Diagram (L = 1.45 +/- 0.004 m, T = 2.416 +/- 0.003 s)
        let pend_code = "\
            g0=grid(x,y,0.25,0.004)*0.12;\
            beam=rect(x,y,-0.15,-0.74,0.68,0.032);\
            mount=tri(x,y,-0.15,-0.64,-0.25,-0.71,-0.05,-0.71);\
            piv=circle(x,y,-0.15,-0.66,0.032);\
            vref=line(x,y,-0.15,-0.66,-0.15,0.58,0.006)*step(0.45,fract(y*14))*0.55;\
            rod=line(x,y,-0.15,-0.66,0.36,0.24,0.015);\
            ang=atan2(x+0.15,y+0.66);\
            arc=ring(x,y,-0.15,-0.66,0.34,0.009)*step(0,ang)*step(ang,0.52);\
            bd=hypot(x-0.36,y-0.24);\
            bob=circle(x,y,0.36,0.24,0.115);\
            spec=exp(-pow(hypot(x-0.32,y-0.20)/0.055,2))*bob;\
            f_t=arrow(x,y,0.36,0.24,0.10,-0.22,0.017);\
            f_mg=arrow(x,y,0.36,0.24,0.36,0.78,0.017);\
            f_tan=arrow(x,y,0.36,0.24,-0.04,0.46,0.017);\
            f_rad=line(x,y,0.36,0.24,0.55,0.58,0.007)*step(0.45,fract(y*14))*0.5;\
            r=clamp(0.04+g0*0.5+0.30*beam+0.45*mount+0.85*piv+0.25*vref+0.75*rod+0.95*arc+bob*(0.16+0.65*spec)+0.12*f_t+0.96*f_mg+0.98*f_tan+0.6*f_rad,0,1);\
            g=clamp(0.06+g0*0.8+0.36*beam+0.55*mount+0.92*piv+0.72*vref+0.82*rod+0.76*arc+bob*(0.52+0.45*spec)+0.88*f_t+0.34*f_mg+0.74*f_tan+0.5*f_rad,0,1);\
            b=clamp(0.10+g0*1.1+0.46*beam+0.68*mount+0.96*piv+0.88*vref+0.90*rod+0.22*arc+bob*(0.62+0.38*spec)+0.82*f_t+0.34*f_mg+0.15*f_tan+0.7*f_rad,0,1)";
        let pend_labels = vec![
            lbl("SIMPLE PENDULUM · FREE-BODY DIAGRAM", 0.0, -0.88, "#F4F6F9", 1.3),
            lbl("PIVOT", -0.15, -0.56, "#CBD5E1", 0.95),
            lbl("29°", -0.02, -0.22, "#FBBF24", 1.1),
            lbl("TENSION T", -0.14, -0.06, "#2DD4BF", 1.15),
            lbl("MG (GRAVITY)", 0.82, 0.70, "#F87171", 1.12),
            lbl("MG*SIN(29°)", -0.34, 0.48, "#FBBF24", 1.15),
            lbl("L = 1.45 ± 0.004 M", -1.12, -0.18, "#5EEAD4", 1.15),
            lbl("T = 2.416 ± 0.003 S", -1.12, 0.04, "#34D399", 1.15),
            lbl("T = 2*π*√(L / G0)", -1.12, 0.26, "#94A3B8", 1.05),
            lbl("CL(0,0,1) EXACT RSS", -1.12, 0.46, "#64748B", 0.95),
        ];

        // 3. Solar System & Kepler's 3rd Law (fbm nebula + starfield + elliptical orbits + velocity vector)
        let solar_code = "\
            neb=fbm(x*1.6+2.1,y*1.6-1.3);\
            stars=step(0.992,noise(x*42,y*42))*0.85;\
            sx=x+0.25; sy=y;\
            sr=hypot(sx,sy);\
            sun=circle(x,y,-0.25,0,0.16);\
            corona=exp(-sr*4.2)*0.75+exp(-sr*1.8)*0.22;\
            o1=exp(-pow((hypot(sx/0.46,sy/0.36)-1)/0.012,2));\
            o2=exp(-pow((hypot(sx/0.86,sy/0.64)-1)/0.009,2));\
            o3=exp(-pow((hypot(sx/1.30,sy/0.86)-1)/0.007,2));\
            p1=circle(x,y,0.16,-0.16,0.042);\
            p2=circle(x,y,0.48,0.34,0.062);\
            p2_at=ring(x,y,0.48,0.34,0.072,0.012);\
            p3=circle(x,y,-1.08,-0.66,0.075);\
            p3_r=exp(-pow((hypot((x+1.08)/0.16,(y+0.66)/0.055)-1)/0.14,2))*0.85;\
            rvec=line(x,y,-0.25,0,0.48,0.34,0.007)*0.65;\
            vvec=arrow(x,y,0.48,0.34,0.82,-0.02,0.015);\
            orb=clamp(o1+o2+o3,0,1);\
            r=clamp(0.02+0.09*neb+stars+sun+corona*1.05+0.24*orb+0.92*p1+0.15*p2+0.2*p2_at+0.88*p3+0.82*p3_r+0.35*rvec+0.22*vvec,0,1);\
            g=clamp(0.03+0.07*neb+stars+0.86*sun+corona*0.58+0.42*orb+0.55*p1+0.68*p2+0.85*p2_at+0.68*p3+0.70*p3_r+0.82*rvec+0.94*vvec,0,1);\
            b=clamp(0.07+0.18*neb+stars+0.22*sun+corona*0.14+0.68*orb+0.30*p1+0.96*p2+0.98*p2_at+0.42*p3+0.48*p3_r+0.76*rvec+0.72*vvec,0,1)";
        let solar_labels = vec![
            lbl("SOLAR SYSTEM · KEPLER 3RD LAW", 0.0, -0.88, "#F4F6F9", 1.3),
            lbl("SUN", -0.25, -0.24, "#FDE047", 1.15),
            lbl("R1 (0.4 AU)", 0.34, -0.25, "#FDBA74", 1.0),
            lbl("R2 (1.0 AU)", 0.48, 0.49, "#38BDF8", 1.1),
            lbl("V (TANGENT)", 0.96, -0.06, "#34D399", 1.05),
            lbl("R3 (1.6 AU)", -1.08, -0.50, "#FCD34D", 1.05),
            lbl("T² / A³ = 4*π² / (G*M)", 1.06, 0.80, "#5EEAD4", 1.1),
        ];

        // 4. Procedural Atmospheric Horizon (fbm mountain ridges + crescent moon + noisy ocean reflection)
        let land_code = "\
            sky_t=clamp((y+1.0)/1.35,0,1);\
            sr=mix(0.03,0.42,pow(sky_t,2.2));\
            sg=mix(0.05,0.22,pow(sky_t,1.9));\
            sb=mix(0.14,0.34,sky_t);\
            glow=exp(-pow((y-0.28)/0.32,2))*exp(-pow((x-0.65)/1.35,2));\
            sr=sr+glow*0.48; sg=sg+glow*0.24; sb=sb+glow*0.14;\
            stars=step(0.988,noise(x*48,y*48))*step(y,-0.08)*(1-sky_t*0.8);\
            moon=clamp(circle(x,y,0.72,-0.52,0.16)-circle(x,y,0.80,-0.56,0.155),0,1);\
            mhalo=exp(-hypot(x-0.72,y+0.52)*4.2)*0.45;\
            h1=0.14-0.38*fbm(x*1.3+1.4,0.5);\
            h2=0.20-0.26*fbm(x*2.4-2.2,3.1);\
            h3=0.26-0.14*fbm(x*4.1+0.7,6.4);\
            m1=step(h1,y)*step(y,0.28);\
            m2=step(h2,y)*step(y,0.28);\
            m3=step(h3,y)*step(y,0.28);\
            sea=step(0.28,y);\
            rip=noise(x*18+fbm(x*6,y*24)*2.0,y*42);\
            shimmer=exp(-pow((x-0.72+(rip-0.5)*0.18)/(0.06+(y-0.28)*0.22),2))*sea*(0.55+0.45*rip);\
            r0=clamp(sr+stars+mhalo*0.95+moon*0.98,0,1);\
            g0=clamp(sg+stars+mhalo*0.86+moon*0.94,0,1);\
            b0=clamp(sb+stars+mhalo*0.72+moon*0.82,0,1);\
            r1=mix(r0,0.12,m1); g1=mix(g0,0.14,m1); b1=mix(b0,0.24,m1);\
            r2=mix(r1,0.07,m2); g2=mix(g1,0.09,m2); b2=mix(b1,0.16,m2);\
            r3=mix(r2,0.03,m3); g3=mix(g2,0.05,m3); b3=mix(b2,0.09,m3);\
            r=clamp(mix(r3,0.04+0.12*rip+0.92*shimmer,sea),0,1);\
            g=clamp(mix(g3,0.08+0.14*rip+0.78*shimmer,sea),0,1);\
            b=clamp(mix(b3,0.16+0.20*rip+0.60*shimmer,sea),0,1)";
        let land_labels = vec![
            lbl("CGRM-CANVAS F64 · FBM + NOISE + SDF", -0.80, 0.88, "#CBD5E1", 0.92),
            lbl("1920X1080 · ZERO DIFFUSION", 1.02, 0.88, "#5EEAD4", 0.92),
        ];

        let scenes: Vec<(&str, &str, HashMap<String, f64>, Vec<CanvasLabel>)> = vec![
            ("level2_rc_circuit_1080p.png", rc_code, rc_vars, rc_labels),
            ("level2_pendulum_fbd_1080p.png", pend_code, HashMap::new(), pend_labels),
            ("level2_solar_kepler_1080p.png", solar_code, HashMap::new(), solar_labels),
            ("level2_procedural_fbm_1080p.png", land_code, HashMap::new(), land_labels),
        ];

        for (fname, code, vars, labels) in scenes {
            let r1 = render_canvas_with_labels(code, 1920, 1080, &vars, &labels).expect(fname);
            let r2 = render_canvas_with_labels(code, 1920, 1080, &vars, &labels).expect(fname);
            assert_eq!(r1.sha256, r2.sha256, "bit-exact parity failed for {fname}");
            let png = encode_png_rgba(r1.width, r1.height, &r1.rgba).expect("png");
            let full = std::path::Path::new(&out_dir).join(fname);
            std::fs::write(&full, &png).expect("write");
            println!(
                "RENDERED {fname} | {}x{} | DSL={} B | PNG={:.1} KB | time={:.1} ms | SHA256={}",
                r1.width,
                r1.height,
                r1.code_bytes,
                (png.len() as f64) / 1024.0,
                r1.render_ms,
                &r1.sha256[..16]
            );
        }
    }

    #[test]
    #[ignore]
    fn validate_jsonl_canvas_shaders() {
        let path = std::env::var("CGRM_JSONL_PATH").expect("set CGRM_JSONL_PATH");
        let text = std::fs::read_to_string(&path).expect("read jsonl");
        let mut checked = 0usize;
        for (i, line) in text.lines().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).expect("json");
            let msgs = v["messages"].as_array().expect("messages");
            if msgs.len() < 3 { continue; }
            let a1 = msgs[2]["content"].as_str().unwrap_or("");
            if let (Some(s), Some(e)) = (a1.find("<cgrm>"), a1.rfind("</cgrm>")) {
                let cmds: Vec<serde_json::Value> = serde_json::from_str(&a1[s + 6..e]).expect("cgrm json");
                for cmd in cmds {
                    if cmd.get("op").and_then(|o| o.as_str()) == Some("canvas") {
                        let code = cmd["code"].as_str().expect("code");
                        compile_canvas_dsl(code).unwrap_or_else(|err| {
                            panic!("Line {} failed Rust compile_canvas_dsl: {err}\ncode: {code}", i + 1)
                        });
                        checked += 1;
                    }
                }
            }
        }
        println!("VALIDATED {checked} canvas shaders in {path} with 0 errors!");
    }

    #[test]
    fn test_canvas_native_alpha_transparency_and_opaque_compat() {
        // 1. Opaque shader (no `alpha`) stays alpha=255 everywhere
        let op = render_canvas_code("r=0.2; g=0.6; b=0.8", 32, 32, &HashMap::new()).unwrap();
        assert!(!op.has_alpha);
        assert!(op.rgba.chunks_exact(4).all(|px| px[3] == 255));

        // 2. Transparent SDF badge (`alpha` with smoothstep edge)
        let tr = render_canvas_with_labels(
            "d=hypot(x,y); alpha=smoothstep(0.65,0.45,d); r=0.12; g=0.88; b=0.76",
            128,
            128,
            &HashMap::new(),
            &[CanvasLabel {
                text: "CGRM".into(),
                x: 0.0,
                y: 0.0,
                color: "#FFFFFF".into(),
                scale: 1.0,
            }],
        )
        .unwrap();
        assert!(tr.has_alpha);
        // Top-left corner (0,0) must be 100% transparent (a == 0)
        assert_eq!(tr.rgba[3], 0);
        // Center (64,64) must be 100% opaque (a == 255)
        let center_idx = (64 * 128 + 64) * 4;
        assert_eq!(tr.rgba[center_idx + 3], 255);
        // Must have genuine anti-aliased semitransparent edge pixels (0 < a < 255)
        let semi = tr.rgba.chunks_exact(4).filter(|px| px[3] > 0 && px[3] < 255).count();
        assert!(semi > 100, "Expected smooth anti-aliased alpha edge, got {semi} pixels");

        // Encoded PNG must be valid RGBA (IHDR color type 6)
        let png = encode_png_rgba(tr.width, tr.height, &tr.rgba).unwrap();
        assert_eq!(png[25], 6);
    }

    #[test]
    fn test_an_engine_value_named_a_is_not_the_transparency() {
        let vars = HashMap::from([("a".to_string(), 0.5)]);
        let read = render_canvas_code("r=a; g=a; b=0", 8, 8, &vars).unwrap();
        assert!(!read.has_alpha);
        assert_eq!(read.rgba[..4], [128, 128, 0, 255]);
        let set = render_canvas_code("r=1; g=1; b=0; alpha=0.5", 8, 8, &vars).unwrap();
        assert!(set.has_alpha);
        assert_eq!(set.rgba[..4], [255, 255, 0, 128]);
        let angle = render_canvas_code("a=atan2(y,x); v=0.5+0.5*sin(6*a); r=v; g=v; b=v", 32, 32, &HashMap::new()).unwrap();
        assert!(!angle.has_alpha && angle.rgba.chunks_exact(4).all(|px| px[3] == 255));
    }

    fn drawn(code: &str) -> CanvasRender {
        render_canvas_code(code, 65, 65, &HashMap::new()).unwrap_or_else(|e| panic!("{code}: {e}"))
    }

    fn refused(code: &str) -> String {
        render_canvas_code(code, 65, 65, &HashMap::new()).map(|r| r.sha256).expect_err(code)
    }

    #[test]
    fn a_program_is_read_as_it_is_written() {
        let rad = "rad = sqrt(x**2 + y**2); ";
        let grey = "; r = v; g = v; b = v";
        for (code, same) in [
            ("v = 0.3 < rad < 0.5", "v = (0.3 < rad) and (rad < 0.5)"),
            ("v = not rad < 0.5", "v = rad >= 0.5"),
            ("v = not (rad < 0.5) and x > 0", "v = (rad >= 0.5) and (x > 0)"),
            ("tau = 0.3; v = exp(-(x + 1) / tau)", "t0 = 0.3; v = exp(-(x + 1) / t0)"),
            ("v = 0.5 * (rad < 0.5) // half as bright", "v = 0.5 * (rad < 0.5)"),
            ("v = rad; // warm\nv = v * 0.5", "v = rad * 0.5"),
            ("R = 0.5; B = rad < R; v = B", "v = rad < 0.5"),
        ] {
            assert_eq!(drawn(&format!("{rad}{code}\n{grey}")).rgb, drawn(&format!("{rad}{same}{grey}")).rgb, "{code}");
        }
    }

    #[test]
    fn labels_inside_the_code_are_told_where_to_go() {
        let list = refused("r = 0; g = 0; b = 0; labels = [{text: \"Lens\", x: 0, y: 0}]");
        assert!(list.contains("'labels' field"), "{list}");
    }

    #[test]
    fn every_shape_with_a_wrong_count_is_told_at_once() {
        let all = refused("a = line(x,y,0,0,1,0); b1 = circle(x,y,0,0,0,0.1); c = ring(x,y,0,0,0.2,0.01); r = a; g = b1; b = c");
        assert!(all.contains("'line' has 6 values") && all.contains("'circle' has 6 values") && !all.contains("'ring'"), "{all}");
    }

    #[test]
    fn a_program_that_would_draw_another_thing_is_refused() {
        for (code, says) in [
            ("v = 0.25 * (x + 1) // 0.1; r = v; g = v; b = v", "floor"),
            ("r = 0.8; g = 0.2; # warm; b = 0.1", "hides 'b = 0.1'"),
            ("R = 0.5; v = x**2 + y**2 < R**2; g = v; b = R", "Give other names"),
            ("rad = hypot(x, y); r = rad < 0.5", "without a value: g, b."),
            ("r = 0.1; g = 0.8; blue = 0.1", "without a value: b."),
            ("rad = hypot(x, y); alpha = rad < 0.5", "call it rad"),
            ("r = glow; glow = 1; g = 0; b = 0", "'glow' has no value yet"),
            ("r = r + 0.1; g = 0; b = 0", "'r' has no value yet"),
        ] {
            assert!(refused(code).contains(says), "{code}: {}", refused(code));
        }
    }

    #[test]
    fn what_the_picture_does_not_tell_is_a_warning() {
        for (code, says) in [
            ("m = hypot(x, y) < 0.5; r = 220 * m; g = 120 * m; b = 40 * m", "up to 220"),
            ("v = log(x); r = v; g = v; b = 0", "log of 0"),
            ("v = sqrt(x); r = v; g = v; b = 0", "root of a negative"),
            ("v = clamp(0, 1, x); r = v; g = v; b = v", "clamp(value, low, high)"),
            ("r = 1; g = x; b = 1; alpha = 0", "nothing can be seen"),
            ("v = -1 - x**2; r = v; g = v; b = v", "one color, #000000"),
            ("v = x == 0.3; r = v; g = v; b = 1", "abs(y) < 0.01"),
            ("rad = hypot(x, y); exp(-rad); r = 0.1; g = 0.2; b = rad", "Statement 2"),
            ("A = circle(x,y,0,0,0.2); B = circle(x,y,0.5,0,0.2); r = A; g = A; b = A", "B can't be seen"),
            ("A = circle(x,y,0,0,0.2); L = line(x,y,0,0,0.5,0,0.02)", "A can't be seen"),
            ("v = (1e200 * x)**2 - (1e200 * y)**2; r = v; g = v; b = v", "not a number"),
        ] {
            assert!(drawn(code).warnings.iter().any(|w| w.contains(says)), "{code}: {:?}", drawn(code).warnings);
        }
        assert!(drawn("c = circle(x,y,0,0,0.4); r = c; g = c; b = 0.2").warnings.is_empty());
    }

    #[test]
    fn a_value_of_the_engine_is_the_same_in_every_pixel() {
        let vars = HashMap::from([("L".to_string(), 0.5), ("tau".to_string(), 0.25), ("r".to_string(), 1.0)]);
        let of = |code: &str| render_canvas_code(code, 9, 9, &vars).unwrap_or_else(|e| panic!("{code}: {e}"));
        let half = of("L = L / 2; y = y * 0; r = L; g = tau; b = 0");
        assert!(half.rgb.chunks_exact(3).all(|p| p == [64, 64, 0]), "{:?}", &half.rgb[..12]);
        assert_eq!(of("c = r * 0.5; r = c; g = 0; b = 0").rgb[..3], [128, 0, 0], "the radius r, until the red is set");
    }
}
