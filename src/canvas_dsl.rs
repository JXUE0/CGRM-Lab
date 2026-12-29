//! Safe zero-eval deterministic IEEE-754 float64 mathematical canvas DSL engine.
//!
//! Features:
//! - Bounded recursive-descent AST compiler (zero `eval`, max 700 tokens, depth <= 28, <= 48 stmts).
//! - Slot-indexed variable storage (zero per-pixel HashMap lookups) + `rayon` parallel row rendering.
//! - Anti-aliased SDF geometric primitives (`circle`, `ring`, `rect`, `line`) for technical diagrams.
//! - Deterministic `SHA-256` over raw `RGB8` bytes and PNG encoding.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

const MAX_TOKENS: usize = 700;
const MAX_DEPTH: usize = 28;
const MAX_STMTS: usize = 48;
const MAX_CODE_LEN: usize = 2400;

const SLOT_X: usize = 0;
const SLOT_Y: usize = 1;
const SLOT_ASPECT: usize = 2;
const SLOT_R: usize = 3;
const SLOT_G: usize = 4;
const SLOT_B: usize = 5;

#[derive(Debug, Clone)]
pub struct CanvasRender {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    #[allow(dead_code)]
    pub rgb: Vec<u8>,
    pub sha256: String,
    pub render_ms: f64,
    pub code_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct CompiledCanvas {
    stmts: Vec<Stmt>,
    slot_names: HashMap<String, usize>,
    num_slots: usize,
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

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut cut = line.len();
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'#' || (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
                cut = i;
                break;
            }
            i += 1;
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    if src.len() > MAX_CODE_LEN {
        return Err(format!("Canvas DSL exceeds {MAX_CODE_LEN} bytes."));
    }
    let cleaned = strip_comments(src);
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
                return Err(format!("Unexpected character '{c}' in canvas DSL."));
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
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        let mut slots = HashMap::new();
        slots.insert("x".into(), SLOT_X);
        slots.insert("y".into(), SLOT_Y);
        slots.insert("aspect".into(), SLOT_ASPECT);
        slots.insert("r".into(), SLOT_R);
        slots.insert("g".into(), SLOT_G);
        slots.insert("b".into(), SLOT_B);
        Self {
            toks,
            pos: 0,
            depth: 0,
            slots,
            next_slot: 6,
        }
    }

    fn slot_for(&mut self, name: &str) -> Result<usize, String> {
        let low = name.to_ascii_lowercase();
        if matches!(low.as_str(), "__proto__" | "prototype" | "constructor") {
            return Err(format!("Forbidden identifier '{name}'."));
        }
        if let Some(&idx) = self.slots.get(&low) {
            return Ok(idx);
        }
        let idx = self.next_slot;
        self.next_slot += 1;
        self.slots.insert(low, idx);
        Ok(idx)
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
                let slot = self.slot_for(&name)?;
                let expr = self.parse_ternary()?;
                return Ok(Stmt {
                    target: Some(slot),
                    expr,
                });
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
        let mut node = self.parse_cmp()?;
        while matches!(self.peek(0), Tok::Kw(k) if k == "and") {
            self.eat();
            let rhs = self.parse_cmp()?;
            node = Expr::Bin(BinOp::And, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_add()?;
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
            let rhs = self.parse_add()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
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
            Tok::Kw(k) if k == "not" => {
                self.eat();
                Ok(Expr::Un(UnOp::Not, Box::new(self.parse_unary()?)))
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
                    match low.as_str() {
                        "pi" => Ok(Expr::Num(std::f64::consts::PI)),
                        "tau" => Ok(Expr::Num(std::f64::consts::TAU)),
                        "e" => Ok(Expr::Num(std::f64::consts::E)),
                        _ => Ok(Expr::Var(self.slot_for(&low)?)),
                    }
                }
                other => Err(format!("Unexpected token {other:?} in canvas DSL.")),
            }
        })();
        self.depth -= 1;
        res
    }

    fn build_call(&self, name: &str, mut args: Vec<Expr>) -> Result<Expr, String> {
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
            _ => Err(format!("Unsupported canvas function '{name}' with {} args.", args.len())),
        }
    }
}

#[inline]
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let d = if (e1 - e0).abs() < 1e-15 { 1e-15 } else { e1 - e0 };
    let t = ((x - e0) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn eval_expr(expr: &Expr, env: &[f64]) -> f64 {
    match expr {
        Expr::Num(v) => *v,
        Expr::Var(slot) => env[*slot],
        Expr::Un(op, a) => {
            let v = eval_expr(a, env);
            match op {
                UnOp::Neg => -v,
                UnOp::Not => if v == 0.0 { 1.0 } else { 0.0 },
                UnOp::Abs => v.abs(),
                UnOp::Sqrt => v.max(0.0).sqrt(),
                UnOp::Sin => v.sin(),
                UnOp::Cos => v.cos(),
                UnOp::Tan => v.tan(),
                UnOp::Exp => v.clamp(-80.0, 80.0).exp(),
                UnOp::Log => v.max(1e-15).ln(),
                UnOp::Inv => 1.0 / if v == 0.0 { 1e-15 } else { v },
                UnOp::Floor => v.floor(),
                UnOp::Ceil => v.ceil(),
                UnOp::Round => v.round(),
                UnOp::Fract => v - v.floor(),
                UnOp::Sign => if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 },
            }
        }
        Expr::Bin(op, a, b) => {
            let av = eval_expr(a, env);
            let bv = eval_expr(b, env);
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
                        av.max(0.0).powf(bv)
                    }
                }
                BinOp::Lt => if av < bv { 1.0 } else { 0.0 },
                BinOp::Gt => if av > bv { 1.0 } else { 0.0 },
                BinOp::Le => if av <= bv { 1.0 } else { 0.0 },
                BinOp::Ge => if av >= bv { 1.0 } else { 0.0 },
                BinOp::Eq => if (av - bv).abs() <= 1e-9 { 1.0 } else { 0.0 },
                BinOp::Ne => if (av - bv).abs() > 1e-9 { 1.0 } else { 0.0 },
                BinOp::And => if av != 0.0 && bv != 0.0 { 1.0 } else { 0.0 },
                BinOp::Or => if av != 0.0 || bv != 0.0 { 1.0 } else { 0.0 },
                BinOp::Min => av.min(bv),
                BinOp::Max => av.max(bv),
                BinOp::Atan2 => av.atan2(bv),
                BinOp::Step => if bv >= av { 1.0 } else { 0.0 },
                BinOp::Hypot => av.hypot(bv),
            }
        }
        Expr::Ter(op, a, b, c) => match op {
            TerOp::Cond => {
                if eval_expr(a, env) != 0.0 {
                    eval_expr(b, env)
                } else {
                    eval_expr(c, env)
                }
            }
            TerOp::Clamp => {
                let av = eval_expr(a, env);
                let lo = eval_expr(b, env);
                let hi = eval_expr(c, env);
                av.max(lo).min(hi)
            }
            TerOp::Mix => {
                let av = eval_expr(a, env);
                let bv = eval_expr(b, env);
                let tv = eval_expr(c, env);
                av * (1.0 - tv) + bv * tv
            }
            TerOp::Smoothstep => {
                let e0 = eval_expr(a, env);
                let e1 = eval_expr(b, env);
                let xv = eval_expr(c, env);
                smoothstep_f64(e0, e1, xv)
            }
        },
        Expr::Circle(args) => {
            let x = eval_expr(&args[0], env);
            let y = eval_expr(&args[1], env);
            let cx = eval_expr(&args[2], env);
            let cy = eval_expr(&args[3], env);
            let rad = eval_expr(&args[4], env).abs();
            let d = (x - cx).hypot(y - cy);
            smoothstep_f64(rad + 0.012, (rad - 0.004).max(0.0), d)
        }
        Expr::Ring(args) => {
            let x = eval_expr(&args[0], env);
            let y = eval_expr(&args[1], env);
            let cx = eval_expr(&args[2], env);
            let cy = eval_expr(&args[3], env);
            let rad = eval_expr(&args[4], env).abs();
            let w = eval_expr(&args[5], env).abs().max(0.002);
            let d = ((x - cx).hypot(y - cy) - rad).abs();
            (-((d / w) * (d / w)).min(80.0)).exp()
        }
        Expr::Rect(args) => {
            let x = eval_expr(&args[0], env);
            let y = eval_expr(&args[1], env);
            let cx = eval_expr(&args[2], env);
            let cy = eval_expr(&args[3], env);
            let hw = eval_expr(&args[4], env).abs();
            let hh = eval_expr(&args[5], env).abs();
            let dx = (x - cx).abs() - hw;
            let dy = (y - cy).abs() - hh;
            let sd = dx.max(dy);
            smoothstep_f64(0.012, -0.004, sd)
        }
        Expr::Line(args) => {
            let x = eval_expr(&args[0], env);
            let y = eval_expr(&args[1], env);
            let x1 = eval_expr(&args[2], env);
            let y1 = eval_expr(&args[3], env);
            let x2 = eval_expr(&args[4], env);
            let y2 = eval_expr(&args[5], env);
            let hw = eval_expr(&args[6], env).abs().max(0.002);
            let vx = x2 - x1;
            let vy = y2 - y1;
            let len2 = (vx * vx + vy * vy).max(1e-12);
            let t = (((x - x1) * vx + (y - y1) * vy) / len2).clamp(0.0, 1.0);
            let px = x1 + t * vx;
            let py = y1 + t * vy;
            let d = (x - px).hypot(y - py);
            smoothstep_f64(hw + 0.008, (hw - 0.004).max(0.0), d)
        }
    }
}

#[inline]
fn to_u8(v: f64) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

pub fn compile_canvas_dsl(src: &str) -> Result<CompiledCanvas, String> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Err("Canvas DSL is empty.".into());
    }
    let toks = tokenize(trimmed)?;
    let mut parser = Parser::new(toks);
    let stmts = parser.parse_all()?;
    Ok(CompiledCanvas {
        stmts,
        slot_names: parser.slots,
        num_slots: parser.next_slot,
        code_bytes: trimmed.len(),
    })
}

pub fn render_canvas(
    compiled: &CompiledCanvas,
    width: u32,
    height: u32,
    extra_vars: &HashMap<String, f64>,
) -> CanvasRender {
    let t0 = Instant::now();
    let w = width.max(2) as usize;
    let h = height.max(2) as usize;
    let aspect = w as f64 / h as f64;

    let mut base_env = vec![0.0_f64; compiled.num_slots];
    base_env[SLOT_ASPECT] = aspect;
    base_env[SLOT_R] = f64::NAN;
    base_env[SLOT_G] = f64::NAN;
    base_env[SLOT_B] = f64::NAN;
    for (k, &v) in extra_vars {
        if let Some(&slot) = compiled.slot_names.get(&k.to_ascii_lowercase()) {
            if slot >= 6 && v.is_finite() {
                base_env[slot] = v;
            }
        }
    }

    let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..h)
        .into_par_iter()
        .map(|py| {
            let mut env = base_env.clone();
            let y = -1.0 + (2.0 * py as f64) / ((h - 1) as f64);
            env[SLOT_Y] = y;
            let mut row_rgba = Vec::with_capacity(w * 4);
            let mut row_rgb = Vec::with_capacity(w * 3);
            for px in 0..w {
                env[SLOT_X] = -aspect + (2.0 * aspect * px as f64) / ((w - 1) as f64);
                env[SLOT_R] = f64::NAN;
                env[SLOT_G] = f64::NAN;
                env[SLOT_B] = f64::NAN;
                let mut last = 0.0;
                for stmt in &compiled.stmts {
                    last = eval_expr(&stmt.expr, &env);
                    if let Some(slot) = stmt.target {
                        env[slot] = last;
                    }
                }
                let rv = if env[SLOT_R].is_finite() { env[SLOT_R] } else { last };
                let gv = if env[SLOT_G].is_finite() { env[SLOT_G] } else { last };
                let bv = if env[SLOT_B].is_finite() { env[SLOT_B] } else { last };
                let r8 = to_u8(rv);
                let g8 = to_u8(gv);
                let b8 = to_u8(bv);
                row_rgba.extend_from_slice(&[r8, g8, b8, 255]);
                row_rgb.extend_from_slice(&[r8, g8, b8]);
            }
            (row_rgba, row_rgb)
        })
        .collect();

    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for (r4, r3) in rows {
        rgba.extend_from_slice(&r4);
        rgb.extend_from_slice(&r3);
    }

    let digest = Sha256::digest(&rgb);
    let mut sha256 = String::with_capacity(64);
    for b in digest {
        sha256.push_str(&format!("{b:02x}"));
    }

    CanvasRender {
        width: w as u32,
        height: h as u32,
        rgba,
        rgb,
        sha256,
        render_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        code_bytes: compiled.code_bytes,
    }
}

pub fn render_canvas_code(
    src: &str,
    width: u32,
    height: u32,
    extra_vars: &HashMap<String, f64>,
) -> Result<CanvasRender, String> {
    let compiled = compile_canvas_dsl(src)?;
    Ok(render_canvas(&compiled, width, height, extra_vars))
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
}
