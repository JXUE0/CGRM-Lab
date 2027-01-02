//! Multi-round CGRM backpack orchestrator and parallel A/B Compare runner.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cgrm::proxy::extract_cgrm_blocks;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backpack::Doubt;
use crate::canvas_dsl::{CanvasLabel, CanvasRender};
use crate::check::{agree, check_reply, claims_cgrm, describe, takes_it, Agreement};
use crate::commands;
use crate::coprocessor::{asks_for_plot, ModuleRegistry, ModuleToggles, RoutingMode, TurnContext};
use crate::llm_client::{chat_completion_stream_ex, goes_round, ChatMsg, CompletionResult, EndpointConfig, Limits, TokenUsage};
use crate::numbers::{scan, NumberCheck};
use crate::sci_module::by_hand;

const MAX_TOOL_ROUNDS: usize = 3;
// The thinking of a model counts in its tokens. Half of these were not enough for one that can't stop thinking.
/// Commands are short, so they need no thinking, and a long text is a model that repeats itself.
const COMMANDS: Limits = Limits { max_tokens: 6144, max_visible: 8000, no_thinking: true };
/// Which of two results reads the question right.
const REVISION: Limits = Limits { max_tokens: 1500, max_visible: 4000, no_thinking: true };
/// The engine already did the work.
const EXPLANATION: Limits = Limits { max_tokens: 6144, max_visible: 12000, no_thinking: true };
/// With no engine behind it. Qwen3.5 thought for minutes before it told who wrote a symphony.
const ALONE: Limits = Limits { max_tokens: 8192, max_visible: 20000, no_thinking: true };
/// How much of its own thinking a model gets back when it ran out of space.
const NOTES: usize = 3000;
/// At zero, a model repeats its mistake word for word.
const RETRY_TEMPERATURE: f32 = 0.5;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnStatus {
    CgrmUsed(Vec<String>),
    PassiveBypassed,
    OffUnassisted,
    CompilerTruncated(String),
    /// The model had the backpacks and answered without them.
    NotUsed,
    /// The model spent all its space on thinking, twice.
    OnlyThought,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceStep {
    pub round: usize,
    pub raw_block: String,
    /// The command that each result answers. Empty in sessions saved before 0.3.
    #[serde(default)]
    pub commands: Vec<Value>,
    pub results: Vec<Value>,
    pub kernel_ms: f64,
}

/// A figure and the payload that draws it again at any width.
#[derive(Debug, Clone)]
pub struct FigureOutcome {
    pub payload: Value,
    pub svg: String,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub reply: String,
    pub status: TurnStatus,
    pub usage: TokenUsage,
    pub llm_ms: f64,
    pub kernel_ms: f64,
    pub canvas_ms: f64,
    pub rounds: usize,
    pub trace: Vec<TraceStep>,
    /// The last calculation of the engine, without the values that it was given.
    pub verified_math: Option<Value>,
    /// Where the numbers of the reply come from. `None` when the engine wasn't used.
    pub number_check: Option<NumberCheck>,
    /// What the model said before CGRM ran, when it answered first.
    pub answered: Option<Answered>,
    pub figure: Option<FigureOutcome>,
    pub canvas_code: Option<String>,
    pub canvas_labels: Vec<CanvasLabel>,
    pub canvas_render: Option<CanvasRender>,
    pub canvas_scalars: HashMap<String, f64>,
    pub thinking: String,
    pub process_log: Vec<String>,
}

/// The answer that a model gave alone, and what it said afterwards if CGRM gave something else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answered {
    pub first: String,
    pub revision: Option<String>,
    /// Whether the revision takes the result of CGRM. It is then the answer that the sheet shows first.
    pub corrected: bool,
}

impl Answered {
    fn alone(answer: &str) -> Self {
        Self { first: answer.into(), revision: None, corrected: false }
    }
}

#[cfg(test)]
impl TurnOutcome {
    pub fn empty() -> Self {
        Turn::new().finish(String::new(), TurnStatus::PassiveBypassed, "")
    }
}

#[derive(Debug, Clone)]
pub struct CompareOutcome {
    pub off: TurnOutcome,
    pub on: TurnOutcome,
    /// The numbers of the unassisted reply against the engine's results of the other one.
    pub off_check: Option<NumberCheck>,
    pub total_token_delta_pct: Option<f64>,
    pub out_token_delta_pct: Option<f64>,
}

#[derive(Debug)]
pub enum ProgressEvent {
    /// What is going on, as a key that the window translates.
    Stage(&'static str),
    ProcessStep(String),
    ThinkingDelta(String),
    StreamDelta(String),
    LiveMath(Value),
    LiveCanvas {
        render: CanvasRender,
    },
    LiveFigure(FigureOutcome),
    CompareDelta { is_on: bool, text: String },
    CompareDone(Result<CompareOutcome, String>),
}

/// What the person reads. A model that wants to correct itself can write commands here, where nobody runs them.
fn sanitize_visible_reply(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<cgrm>") {
        out.push_str(&rest[..start]);
        rest = rest[start..].find("</cgrm>").map_or("", |end| &rest[start + end + 7..]);
    }
    out.push_str(rest);
    let text = out.replace("<res>", "").replace("</res>", "").replace("```json\n\n```", "").trim().to_string();
    // Coder 7B gave the results back as they came, or an empty list, as its answer.
    let is_data = text == "[]" || (text.contains("\"ok\":") && matches!(serde_json::from_str::<Value>(&text), Ok(Value::Array(_) | Value::Object(_))));
    if is_data { String::new() } else { text }
}

/// Commands that a model wrote without the `<cgrm>` tags. A program that it only shows is not one.
fn untagged(content: &str, registry: &ModuleRegistry) -> Option<Vec<Value>> {
    let written = commands::read(content, true).ok()?.commands;
    let known = |c: &Value| c["op"].as_str().is_some_and(|op| op == "explain" || registry.owner(op).is_some());
    (!written.is_empty() && written.iter().all(known)).then_some(written)
}

/// The results without what a model repeats and nobody asked for: hashes, sizes and times.
fn for_the_model(results: &[Value]) -> String {
    let mut results = results.to_vec();
    for fields in results.iter_mut().filter_map(Value::as_object_mut) {
        for key in ["sha256", "bytes", "width", "height", "render_ms", "latency_ms", "labels"] {
            fields.remove(key);
        }
        // A sound or a solid has no verdict, and a model told that "the sound is a sound (verdict)".
        if fields.get("kind").is_some_and(|k| k == "audio") || fields.get("verdict").is_some_and(|v| v == "solid") {
            fields.remove("verdict");
        }
        if let Some(level) = fields.remove("peak_dbfs") {
            fields.insert("loudest_level".into(), json!({"value": level, "unit": "dB, where 0 is the maximum"}));
        }
    }
    // The word that commands use. A model that reads "rss" explains it as the error of the residuals.
    json!(results).to_string().replace("err_rss comes", "the err of a result comes").replace("err_rss", "err")
}

/// The doubts about the last commands, which can use what the ones before them calculated.
fn doubts_of_last(registry: &ModuleRegistry, trace: &[TraceStep], question: &str) -> Vec<(usize, Doubt)> {
    let Some((_, before)) = trace.split_last() else { return Vec::new() };
    let first: usize = before.iter().map(|s| s.commands.len().min(s.results.len())).sum();
    let (commands, results): (Vec<Value>, Vec<Value>) = trace.iter().flat_map(|s| s.commands.iter().cloned().zip(s.results.iter().cloned())).unzip();
    registry.doubts(&commands, &results, question).into_iter().filter(|(i, _)| *i >= first).map(|(i, d)| (i - first, d)).collect()
}

/// A plot is drawn without a result that nobody calculated. It may be what the question asks for.
fn left_out(results: &[Value]) -> Option<String> {
    let note = results.iter().filter_map(|r| r["notes"].as_array()).flatten().filter_map(Value::as_str).find(|n| n.contains("because nothing calculated it"))?;
    Some(format!("{note} If my question asks for it, add the eval that calculates it."))
}

/// For the explanation of a result that Lab still doubts.
fn still_doubtful(why: Option<&str>) -> String {
    why.map_or(String::new(), |why| format!(" One doubt is left: {why} Unless it is mistaken, start by telling me that the result may not be what I asked for, and why."))
}

fn said(role: &str, content: impl Into<String>) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// Whether a question gives some unit. To `x = 1, 2, 3; y = 3.1, 5.2, 6.8` two models added the s and the cm of an example
/// of Lab, and the slope of 2.01 came out as 0.0201 m/s.
fn gives_unit(question: &str, unit: &str) -> bool {
    unit.is_empty() || scan(question).iter().any(|w| w.has_unit()) || question.split(|c: char| !c.is_alphanumeric() && c != '/' && c != '^').any(|w| w == unit)
}

const INVENTED: &str = "The model told a result that CGRM never gave, so Lab asked it again";

/// For an answer that speaks of results when nothing ran.
fn made_nothing() -> &'static str {
    "CGRM ran nothing for this question, so what you say that it processed, measured or calculated doesn't exist. If you need it, write only <cgrm>need NAME</cgrm> with the name of a backpack, or its commands if you know them, and STOP. If not, answer again from the start, in the SAME language as my question and in your own words: with no JSON, no measured values, and nothing that CGRM would have done."
}

/// The backpacks that are on and not open for this question, each with what it does.
fn closed(registry: &ModuleRegistry, toggles: &ModuleToggles, open: &[&'static str]) -> Vec<(&'static str, &'static str)> {
    const DO: &[(&str, &str)] = &[
        ("sci", "calculates with units and uncertainties, and fits data"), ("canvas", "draws plots and diagrams"), ("audio", "makes a sound that I can hear, and measures it"),
        ("solid", "builds a 3D solid, weighs it and gives the file to print"), ("logic", "checks an argument, a schedule, a puzzle or a route"),
    ];
    let free = registry.ids().into_iter().filter(|id| ModuleRegistry::is_enabled(id, toggles) && !open.contains(id));
    free.filter_map(|id| DO.iter().find(|(known, _)| *known == id)).copied().collect()
}

/// For a question whose words call no backpack: the model may still see that it needs one.
fn may_ask(closed: &[(&str, &str)]) -> Option<String> {
    let list: String = closed.iter().map(|(id, does)| format!("- {id}: {does}\n")).collect();
    (!closed.is_empty()).then(|| format!(
        "You answer inside CGRM-Lab. These backpacks do for you what a text can't:\n{list}If my question needs one, write only <cgrm>need NAME</cgrm>, with its name, and STOP: I will tell you how to use it. So never say that you can't make a sound, a drawing or a 3D piece. For anything else, answer as you usually do, and don't speak of the backpacks."
    ))
}

fn is_bare_need(content: &str) -> bool {
    content.trim_start().starts_with("need ") && content.split_whitespace().count() <= 4
}

/// The backpacks that a model asks for, by their name or by writing one of their commands.
fn wanted(content: &str, registry: &ModuleRegistry, closed: &[(&'static str, &str)]) -> Vec<&'static str> {
    // Coder 7B writes "need solid" and nothing else, with no tags.
    let asked = match content.split_once("<cgrm>") {
        Some((_, asked)) => asked.split("</cgrm>").next().unwrap_or_default(),
        None if is_bare_need(content) => content,
        None => return Vec::new(),
    };
    let ops: Vec<&str> = match commands::read(asked, true) {
        Ok(written) if !written.commands.is_empty() => written.commands.iter().filter_map(|c| registry.owner(c["op"].as_str()?)).collect(),
        _ => asked.split(|c: char| !c.is_alphanumeric()).collect(),
    };
    closed.iter().map(|(id, _)| *id).filter(|id| ops.contains(id)).collect()
}

/// The backpacks that make what a model alone can't.
const MAKERS: &[&str] = &["canvas", "audio", "solid"];

fn thing_of(id: &str, prompt: &str) -> Option<&'static str> {
    match id {
        "canvas" if asks_for_plot(prompt) => Some("plot, with \"op\":\"figure\""),
        "canvas" => Some("drawing"),
        "audio" => Some("sound"),
        "solid" => Some("3D solid"),
        _ => None,
    }
}

/// What a question asked to make and no command made. Small models calculate and forget the drawing.
fn not_made(active: &[&'static str], used: &[&'static str], prompt: &str) -> Option<&'static str> {
    MAKERS.iter().filter(|id| active.contains(id) && !used.contains(id)).find_map(|id| thing_of(id, prompt))
}

/// Without this, a model alone writes a page of Python for a piece, or says that it can't make sounds.
fn leave_the_making(makes: &[&str]) -> String {
    let things: Vec<&str> = makes.iter().map(|id| match *id {
        "audio" => "the sound",
        "solid" => "the 3D piece",
        _ => "the drawing",
    }).collect();
    if things.is_empty() {
        return String::new();
    }
    format!(
        "\n\n(CGRM-Lab makes {} for me in another step. So give me only the number or the name that I ask for, with the sums that lead to it. Leave out any drawing with characters, any program and any description of it, don't say that you can't make it, and don't speak of this note.)",
        things.join(" and ")
    )
}

/// Whether a question wants a number, a name or a yes, and not only a thing to see or hear.
fn wants_a_value(prompt: &str) -> bool {
    const WORDS: &[&str] = &[
        "cuánt", "cuant", "cuál", "cual ", "cuales", "dónde", "donde", "calcula", "halla", "encuentra", "obtén", "obten ", "averigua", "resuelve", "estima", "dime", "qué volumen", "que volumen",
        "qué masa", "qué peso", "qué área", "qué porcentaje", "qué parte", "qué fracción", "qué distancia", "qué velocidad", "qué temperatura", "qué altura", "qué longitud", "qué tiempo", "qué número", "qué valor", "qué probabilidad", "qué tan", "se deduce", "es posible", "es mayor", "es menor", "hay ", "pesa", "how many", "how much", "how far", "how long", "how fast", "how high", "how big", "how heavy",
        "how old", "how soon", "how often", "how late", "what", "which", "where", "when ", "calculate", "find ", "solve", "compute", "determine", "estimate", "tell me", "does it follow", "is it ", "are they", "do they",
        "ajusta", "fit a", "who ", "quién", "quien ",
    ];
    let low = prompt.to_lowercase();
    WORDS.iter().any(|w| low.contains(w))
}

/// "Haz", "make" and the like, at the start of a sentence or after an "and".
fn asks_to_make(prompt: &str) -> bool {
    const VERBS: &[&str] = &[
        "haz", "hazme", "házmelo", "hazlo", "crea", "créame", "creame", "genera", "génerame", "dibuja", "dibújame", "dibujame", "dibújalo", "grafica", "construye", "diseña", "fabrica", "toca",
        "make", "create", "build", "generate", "draw", "design", "plot", "sketch", "play", "render",
    ];
    const BEFORE: &[&str] = &["and", "y", "then", "luego", "después", "please", "favor", "also", "también", "ahora", "now", "can you", "could you"];
    let low = prompt.to_lowercase();
    low.split(['.', '?', '!', '¿', '¡', '\n', ',', ';', ':']).any(|s| {
        let words: Vec<&str> = s.split_whitespace().collect();
        let joined = |i: usize| i == 0 || BEFORE.iter().any(|b| words[..i].ends_with(&b.split(' ').collect::<Vec<_>>()));
        words.iter().enumerate().any(|(i, w)| VERBS.contains(w) && joined(i))
    })
}

/// "I want a steel cube that I can hold in my hand" and "What do two tones of 300 and 306 Hz sound like?" ask for the thing
/// itself. `has_maker` is whether a backpack that makes things is open for the question.
fn only_wants_a_thing(prompt: &str, has_maker: bool) -> bool {
    let low = prompt.to_lowercase();
    let why = ["why", "por qué", "explain", "explica", "how do", "cómo func", "como func"].iter().any(|w| low.contains(w));
    let heard = low.contains("sound like") || low.contains("sounds like");
    let rest = if heard { low.replace("what do", "").replace("what would", "") } else { low };
    !wants_a_value(&rest) && (asks_to_make(prompt) || (has_maker && !why))
}

/// Whether a question that has a backpack for making something wants that thing, and not only a number about it.
fn wants_the_thing(prompt: &str) -> bool {
    let low = prompt.to_lowercase();
    asks_to_make(prompt) || asks_for_plot(prompt) || ["suena", "sound like", "let me hear", "oír", "oir ", "show me", "muéstrame", "enséñame"].iter().any(|w| low.contains(w))
}

/// What a turn has gathered so far.
struct Turn {
    ctx: TurnContext,
    usage: TokenUsage,
    llm_ms: f64,
    kernel_ms: f64,
    canvas_ms: f64,
    rounds: usize,
    trace: Vec<TraceStep>,
    verified_math: Option<Value>,
    /// The modules that answered, in the order of the registry.
    used: Vec<&'static str>,
    /// Why the last commands could not be read.
    unread: Option<String>,
    thinking: String,
    process_log: Vec<String>,
}

impl Turn {
    fn new() -> Self {
        Self {
            ctx: TurnContext::new(),
            usage: TokenUsage::default(),
            llm_ms: 0.0,
            kernel_ms: 0.0,
            canvas_ms: 0.0,
            rounds: 0,
            trace: Vec::new(),
            verified_math: None,
            used: Vec::new(),
            unread: None,
            thinking: String::new(),
            process_log: Vec::new(),
        }
    }

    fn add_completion(&mut self, comp: &CompletionResult) {
        self.rounds += 1;
        if comp.retried {
            self.process_log.push(ONLY_THOUGHT.into());
        }
        self.usage.add(&comp.usage);
        self.llm_ms += comp.latency_ms;
        if !comp.reasoning.is_empty() {
            if !self.thinking.is_empty() {
                self.thinking.push('\n');
            }
            self.thinking.push_str(&comp.reasoning);
        }
    }

    fn uses(&mut self, id: &'static str) {
        if !self.used.contains(&id) {
            self.used.push(id);
        }
    }

    /// Whether no command gave a result. A value that the engine only took is none.
    fn made_nothing(&self) -> bool {
        self.trace.iter().flat_map(|s| s.commands.iter().zip(&s.results)).all(|(c, r)| r["ok"] != true || c["op"] == "assert" || c["op"] == "explain")
    }

    /// What the engines accepted, each command once: one that corrects itself repeats the ones that were right.
    fn ran(&self) -> (Vec<Value>, Vec<Value>) {
        let mut out: (Vec<Value>, Vec<Value>) = Default::default();
        for (command, result) in self.trace.iter().flat_map(|s| s.commands.iter().zip(&s.results)) {
            if result["ok"] == true && !out.0.contains(command) {
                out.0.push(command.clone());
                out.1.push(result.clone());
            }
        }
        out
    }

    /// What the model has cost until now, without the commands.
    fn so_far(&self) -> Self {
        let (usage, thinking, process_log) = (self.usage.clone(), self.thinking.clone(), self.process_log.clone());
        Self { usage, llm_ms: self.llm_ms, rounds: self.rounds, thinking, process_log, ..Self::new() }
    }

    fn end_with(mut self, answered: Answered, question: &str) -> TurnOutcome {
        if self.made_nothing() {
            // Values that the engine only took are no use of it.
            self.used.clear();
        }
        let status = self.used_status();
        let reply = answered.revision.clone().filter(|_| answered.corrected).unwrap_or_else(|| answered.first.clone());
        let mut out = self.finish(reply, status, question);
        out.answered = Some(answered);
        out
    }

    fn used_status(&self) -> TurnStatus {
        match &self.unread {
            _ if !self.used.is_empty() => TurnStatus::CgrmUsed(self.used.iter().map(|id| id.to_string()).collect()),
            Some(error) => TurnStatus::CompilerTruncated(error.clone()),
            None => TurnStatus::NotUsed,
        }
    }

    /// Ends the turn. `question` is the conversation so far, whose numbers the reply may repeat.
    fn finish(mut self, reply: String, status: TurnStatus, question: &str) -> TurnOutcome {
        let calculated = self.used.iter().any(|id| *id != "canvas");
        let number_check = calculated.then(|| check_reply(&reply, &self.trace, question));
        if let Some(check) = &number_check {
            self.process_log.push(format!("{}.", describe(check)));
        }
        let (canvas_code, canvas_labels, canvas_render) = match self.ctx.latest_canvas {
            Some((code, labels, render)) => (Some(code), labels, Some(render)),
            None => (None, Vec::new(), None),
        };
        TurnOutcome {
            reply,
            status,
            usage: self.usage,
            llm_ms: self.llm_ms,
            kernel_ms: self.kernel_ms,
            canvas_ms: self.canvas_ms,
            rounds: self.rounds,
            trace: self.trace,
            verified_math: self.verified_math,
            number_check,
            answered: None,
            figure: self.ctx.latest_figure.map(figure_outcome),
            canvas_code,
            canvas_labels,
            canvas_render,
            canvas_scalars: self.ctx.scalars,
            thinking: self.thinking,
            process_log: self.process_log,
        }
    }

    fn unreadable(&mut self, round: usize, raw_block: String, err: &str) {
        self.process_log.push(format!("The commands could not be read: {err}"));
        self.unread = Some(err.to_string());
        self.trace.push(TraceStep {
            round,
            raw_block,
            commands: Vec::new(),
            results: vec![json!({"ok": false, "code": "ERR_PARSE", "error": err})],
            kernel_ms: 0.0,
        });
    }
}

fn figure_outcome((payload, figure): (Value, cgrm_figure::Figure)) -> FigureOutcome {
    FigureOutcome { payload, sha256: figure.sha256(), svg: figure.svg }
}

/// Commands that Lab runs before asking the model, such as the reading of a picture. Gives what the model has to know.
fn run_given(turn: &mut Turn, registry: &ModuleRegistry, given: &[Value]) -> String {
    if given.is_empty() {
        return String::new();
    }
    let started = Instant::now();
    let mut results = Vec::with_capacity(given.len());
    for command in given {
        let Some(id) = command["op"].as_str().and_then(|op| registry.owner(op)) else { continue };
        let result = registry.dispatch_command(&mut turn.ctx, &[id], command);
        if result["ok"] == true {
            turn.uses(id);
        }
        turn.process_log.push(format!("CGRM read the {id}: {}", result["means"].as_str().or(result["error"].as_str()).unwrap_or("done")));
        results.push(result);
    }
    let kernel_ms = started.elapsed().as_secs_f64() * 1000.0;
    turn.kernel_ms += kernel_ms;
    let told = format!("\n\n<picture>{}</picture>\nYou can't see the picture. This is what CGRM measured in it. If its warnings say that it is a rough reading, say so.", json!(results));
    turn.trace.push(TraceStep { round: 0, raw_block: String::new(), commands: given.to_vec(), results, kernel_ms });
    told
}

const ONLY_THOUGHT: &str = "The model ran out of space while it was thinking, so Lab asks again with its notes";

/// Whether a model wrote nothing that serves, because it was still thinking.
fn only_thought(comp: &CompletionResult, commands: bool) -> bool {
    let thinking_aloud = commands && comp.cut && !comp.content.contains("<cgrm>") && !comp.content.contains("\"op\"");
    let empty = !comp.content.contains("<cgrm>") && sanitize_visible_reply(&comp.content).is_empty();
    thinking_aloud || (empty && (comp.cut || !comp.reasoning.trim().is_empty()))
}

/// The last `most` bytes of a text, from the start of a letter.
fn tail(text: &str, most: usize) -> &str {
    let from = text.len().saturating_sub(most);
    (from..=text.len()).find_map(|i| text.get(i..)).unwrap_or_default()
}

/// Asks the model. One that only thinks gets its notes back and a second chance.
fn ask(
    cfg: &EndpointConfig,
    conv: &[ChatMsg],
    limits: Limits,
    stop: Option<&str>,
    cancel: &Arc<AtomicBool>,
    on_event: &mut dyn FnMut(ProgressEvent),
) -> Result<CompletionResult, String> {
    // What a model writes before its commands is not an answer yet.
    let commands = stop.is_some();
    let once = |conv: &[ChatMsg], on_event: &mut dyn FnMut(ProgressEvent)| {
        chat_completion_stream_ex(cfg, conv, limits, stop, cancel, |delta, is_r| {
            let delta = delta.to_string();
            on_event(if is_r || commands { ProgressEvent::ThinkingDelta(delta) } else { ProgressEvent::StreamDelta(delta) });
        })
    };
    let first = once(conv, on_event)?;
    if !only_thought(&first, commands) {
        return Ok(first);
    }
    let thought = [first.reasoning.trim(), first.content.trim()].join("\n").trim().to_string();
    let mut conv = conv.to_vec();
    if let Some(last) = conv.last_mut() {
        let what = if commands { "only the commands, in <cgrm>[...]</cgrm>" } else { "the answer" };
        last.content.push_str(&format!(
            "\n\n(You already thought about this until you ran out of space, and wrote nothing. Your notes end like this:\n{}\n\nDon't think about it again. Write {what} now.)",
            tail(&thought, NOTES)
        ));
    }
    on_event(ProgressEvent::Stage("again"));
    let mut second = once(&conv, on_event)?;
    second.reasoning = [thought.as_str(), second.reasoning.trim()].join("\n\n").trim().to_string();
    second.usage.add(&first.usage);
    second.latency_ms += first.latency_ms;
    second.retried = true;
    Ok(second)
}

fn conversation(history: &[ChatMsg], prompt: &str) -> String {
    history.iter().map(|m| m.content.as_str()).chain([prompt]).collect::<Vec<_>>().join("\n")
}

pub fn run_turn<F: FnMut(ProgressEvent)>(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    toggles: &ModuleToggles,
    registry: &ModuleRegistry,
    cancel: &Arc<AtomicBool>,
    on_event: F,
) -> Result<TurnOutcome, String> {
    run_turn_with(cfg, history, prompt, &[], toggles, registry, cancel, on_event)
}

/// `given` are commands that come with the question and that the model didn't write.
#[allow(clippy::too_many_arguments)]
pub fn run_turn_with<F: FnMut(ProgressEvent)>(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    given: &[Value],
    toggles: &ModuleToggles,
    registry: &ModuleRegistry,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Result<TurnOutcome, String> {
    let routed = registry.routed(history, prompt, toggles);
    let mut active_ids = registry.active_ids_for_prompt(&routed, toggles);
    let mut turn = Turn::new();
    // Whether the model asked for the backpack by its name.
    let mut itself = false;
    if !given.is_empty() {
        on_event(ProgressEvent::Stage("reading"));
    }
    let asked = format!("{prompt}{}", run_given(&mut turn, registry, given));

    // "If 45 of them eat 3.5 pounds in 8 days..." calls no backpack by its words, and its sum can be checked.
    let sums = toggles.first && toggles.mode == RoutingMode::Auto && toggles.sci && given.is_empty() && wants_a_value(prompt) && scan(prompt).len() > 1;
    if active_ids.is_empty() && sums {
        active_ids.push("sci");
    }

    // No commands to teach: the model answers as it would alone, and off, without a word of Lab.
    if active_ids.is_empty() {
        let mut msgs = Vec::with_capacity(history.len() + 2);
        // With the list in front, Qwen3.5 4B told a sum in tags that nobody runs. A question for a number doesn't need it.
        let alone = toggles.mode == RoutingMode::Off || !given.is_empty() || (toggles.first && wants_a_value(prompt) && !asks_to_make(prompt));
        let free = if alone { Vec::new() } else { closed(registry, toggles, &[]) };
        msgs.extend(may_ask(&free).map(|text| said("system", text)));
        msgs.extend_from_slice(history);
        msgs.push(said("user", asked.clone()));
        let (status, step_msg) = if !given.is_empty() {
            (turn.used_status(), "The model answers with what CGRM read in the picture".to_string())
        } else if toggles.mode == RoutingMode::Off {
            (
                TurnStatus::OffUnassisted,
                "CGRM is off, so the model answers alone".to_string(),
            )
        } else {
            (
                TurnStatus::PassiveBypassed,
                "The question needs no backpack, so the model answers alone".to_string(),
            )
        };
        on_event(ProgressEvent::Stage("writing"));
        // A model that asks for a backpack writes that and nothing else, and it isn't an answer to show.
        let mut once = |msgs: &[ChatMsg]| {
            let mut held = String::new();
            let mut shows = free.is_empty();
            ask(cfg, msgs, ALONE, None, cancel, &mut |event| match event {
                ProgressEvent::StreamDelta(text) if !shows => {
                    held.push_str(&text);
                    let start = held.trim_start();
                    shows = !start.starts_with("<cgrm>") && !"<cgrm>".starts_with(start) && !"need ".starts_with(start) && !is_bare_need(start);
                    if shows {
                        on_event(ProgressEvent::StreamDelta(std::mem::take(&mut held)));
                    }
                }
                event => on_event(event),
            })
        };
        let mut comp = once(&msgs)?;
        turn.add_completion(&comp);
        if !free.is_empty() && wanted(&comp.content, registry, &free).is_empty() && claims_cgrm(&comp.content) {
            turn.process_log.push(INVENTED.into());
            msgs.push(said("assistant", comp.content));
            msgs.push(said("user", made_nothing()));
            comp = once(&msgs)?;
            turn.add_completion(&comp);
        }
        active_ids = wanted(&comp.content, registry, &free);
        if active_ids.is_empty() {
            on_event(ProgressEvent::ProcessStep(step_msg.clone()));
            turn.process_log.push(step_msg);
            let reply = if free.is_empty() { comp.content.trim().to_string() } else { sanitize_visible_reply(&comp.content) };
            let status = if reply.is_empty() && turn.used.is_empty() { TurnStatus::OnlyThought } else { status };
            return Ok(turn.finish(reply, status, prompt));
        }
        itself = true;
        let note = format!("The model asked for a backpack: {}", active_ids.join(", "));
        on_event(ProgressEvent::ProcessStep(note.clone()));
        turn.process_log.push(note);
        // A plot takes its numbers from the calculations.
        if active_ids.contains(&"canvas") && free.iter().any(|(id, _)| *id == "sci") {
            active_ids = registry.ids().into_iter().filter(|id| active_ids.contains(id) || *id == "sci").collect();
        }
    }

    // Numbers from earlier in the conversation are not the model's invention.
    let question = conversation(history, prompt);

    let makes: Vec<&'static str> = active_ids.iter().copied().filter(|id| MAKERS.contains(id) && wants_the_thing(&routed)).collect();
    let work = Work { cfg, history, prompt, routed: &routed, question: &question, asked, registry, toggles, cancel, itself };
    // On questions that Lab had never seen, Qwen3.5 4B was right in 23 of 26 alone and in 17 when it had to start with
    // the commands: it skipped the reasoning. So its own answer goes first, and CGRM checks it.
    let only_makes = only_wants_a_thing(&routed, active_ids.iter().any(|id| ["audio", "solid"].contains(id)) || !makes.is_empty());
    if !toggles.first || !given.is_empty() || only_makes {
        return run_commands(work, active_ids, None, turn, &mut on_event);
    }
    on_event(ProgressEvent::Stage("writing"));
    let mut msgs = history.to_vec();
    msgs.push(said("user", format!("{prompt}{}", leave_the_making(&makes))));
    let mut alone = ask(cfg, &msgs, ALONE, None, cancel, &mut on_event)?;
    turn.add_completion(&alone);
    if goes_round(&alone.content) {
        let again = EndpointConfig { temperature: cfg.temperature.max(RETRY_TEMPERATURE), ..cfg.clone() };
        turn.process_log.push("The model repeated the same text, so it answers again".into());
        on_event(ProgressEvent::Stage("writing"));
        alone = ask(&again, &msgs, ALONE, None, cancel, &mut on_event)?;
        turn.add_completion(&alone);
    }
    let answer = sanitize_visible_reply(&alone.content);
    if answer.is_empty() {
        return run_commands(work, active_ids, None, turn, &mut on_event);
    }
    turn.process_log.push("The model answered alone first".into());
    on_event(ProgressEvent::Stage("comparing"));
    let kept = turn.so_far();
    // The answer is already on the screen: whatever stops the check, it stays, and the sheet says that nobody checked it.
    run_commands(work, active_ids, Some(answer.clone()), turn, &mut on_event).or_else(|why| {
        let mut turn = kept;
        turn.process_log.push(format!("The check stopped: {why}"));
        Ok(turn.end_with(Answered::alone(&answer), &question))
    })
}

/// A question on its way through the commands.
struct Work<'a> {
    cfg: &'a EndpointConfig,
    history: &'a [ChatMsg],
    prompt: &'a str,
    /// The text that says which backpacks it needs.
    routed: &'a str,
    /// The conversation so far, whose numbers aren't the model's.
    question: &'a str,
    /// The question as the model gets it.
    asked: String,
    registry: &'a ModuleRegistry,
    toggles: &'a ModuleToggles,
    cancel: &'a Arc<AtomicBool>,
    /// Whether the model asked for its backpack by its name.
    itself: bool,
}

/// The commands, their results and what is said of them. `before` is what the model answered alone.
fn run_commands(
    work: Work,
    mut active_ids: Vec<&'static str>,
    before: Option<String>,
    mut turn: Turn,
    on_event: &mut dyn FnMut(ProgressEvent),
) -> Result<TurnOutcome, String> {
    let Work { cfg, history, prompt, routed, question, ref asked, registry, toggles, cancel, itself } = work;
    let mut makes: Vec<&'static str> = active_ids.iter().copied().filter(|id| MAKERS.contains(id)).collect();
    makes.retain(|_| before.is_none() || wants_the_thing(routed));

    // The list of the others is here only when nothing that is open can make what the question asks for: with it always,
    // Coder 7B had the guide of a sound and asked for the drawings. The words of "haz una alarma que pita a 1000 Hz" call the calculations and not the sounds, so the model chooses.
    let makers: Vec<(&str, &str)> = closed(registry, toggles, &active_ids).into_iter().filter(|(id, _)| MAKERS.contains(id)).collect();
    let others = may_ask(&makers).filter(|_| before.is_none() && makes.is_empty() && asks_to_make(routed));
    let guide = |open: &[&'static str]| {
        let more = others.as_ref().filter(|_| !open.iter().any(|id| MAKERS.contains(id))).map_or(String::new(), |text| format!("\n\n{text}"));
        registry.build_system_prompt(open, routed) + &more
    };
    let mut conv = Vec::with_capacity(history.len() + 6);
    conv.push(ChatMsg {
        role: "system".into(),
        content: guide(&active_ids),
    });
    conv.extend_from_slice(history);
    conv.push(ChatMsg {
        role: "user".into(),
        content: asked.clone(),
    });
    if let Some(answer) = &before {
        conv.push(said("assistant", answer.as_str()));
        let thing = makes.iter().filter_map(|id| thing_of(id, routed)).collect::<Vec<_>>().join(" and the ");
        let make = if thing.is_empty() { String::new() } else { format!(" They must also make the {thing} that I asked for, because nothing has made it yet.") };
        conv.push(said("user", format!(
            "Nobody has checked that answer. Write the commands that work out its numbers and verdicts again from the data of my question, not from your answer.{make} Write them in <cgrm>[...]</cgrm>, and STOP."
        )));
    }

    let route_step = format!("Backpacks for this question: {}", active_ids.join(", "));
    turn.process_log.push(route_step.clone());
    on_event(ProgressEvent::ProcessStep(route_step));

    let mut failed: Vec<Value> = Vec::new();
    // How much of the conversation holds before the first commands that failed.
    let mut sound = conv.len();
    let mut reminded = false;
    // The doubt about the last commands, and the one that the model was already asked about.
    let mut doubt: Option<String> = None;
    let mut doubted: Option<String> = None;
    let mut again = cfg.clone();
    for round in 1..=MAX_TOOL_ROUNDS {
        let step_lbl = format!("Round {round} of {MAX_TOOL_ROUNDS}: the model writes its commands");
        turn.process_log.push(step_lbl.clone());
        on_event(ProgressEvent::Stage(if round > 1 { "correcting" } else if before.is_some() { "comparing" } else { "asking" }));
        on_event(ProgressEvent::ProcessStep(step_lbl));

        let comp = ask(&again, &conv, COMMANDS, Some("</cgrm>"), cancel, on_event)?;
        turn.add_completion(&comp);

        let more = wanted(&comp.content, registry, &closed(registry, toggles, &active_ids));
        if !more.is_empty() {
            let note = format!("The model asked for a backpack: {}", more.join(", "));
            on_event(ProgressEvent::ProcessStep(note.clone()));
            turn.process_log.push(note);
            active_ids.extend(more);
            // With its commands already written, there is nothing to teach.
            if !comp.content.contains("\"op\"") && round < MAX_TOOL_ROUNDS {
                conv[0].content = guide(&active_ids);
                conv.push(said("assistant", comp.content));
                conv.push(said("user", "It is open, and its guide is now with the others. Write all the commands for my question in <cgrm>[...]</cgrm> and STOP."));
                sound = conv.len();
                continue;
            }
        }

        let blocks = extract_cgrm_blocks(&comp.content);
        let tagged = comp.content.contains("<cgrm>");
        let whole = !comp.cut;
        let read = if tagged {
            blocks.iter().map(|b| commands::read(b, whole)).collect::<Result<Vec<_>, _>>().and_then(|w| match w.is_empty() {
                true => Err("The <cgrm> tag is empty.".to_string()),
                false => Ok(w),
            })
        } else if let Some(commands) = untagged(&comp.content, registry) {
            let note = "The model wrote its commands without the <cgrm> tags".to_string();
            turn.process_log.push(note.clone());
            on_event(ProgressEvent::ProcessStep(note));
            Ok(vec![commands::Written { commands, mended: false }])
        } else {
            let silent = only_thought(&comp, true) || sanitize_visible_reply(&comp.content).is_empty();
            if let Some(answer) = before.as_ref().filter(|_| silent) {
                return settle(&work, answer, turn, on_event);
            }
            if silent && !turn.used.is_empty() {
                // What it was asked to correct stays as it was, and what it calculated still needs its explanation.
                if let Some(last) = conv.last_mut() {
                    last.content.push_str("\n\n(Send no more commands. Answer my question now with the results that you already have, in its SAME language.)");
                }
                break;
            }
            if silent {
                turn.process_log.push("The model wrote no commands and no answer".into());
                return Ok(turn.finish(String::new(), TurnStatus::OnlyThought, question));
            }
            let clean = sanitize_visible_reply(&comp.content);
            if turn.used.is_empty() && claims_cgrm(&clean) && round < MAX_TOOL_ROUNDS {
                turn.process_log.push(INVENTED.into());
                conv.push(said("assistant", comp.content));
                conv.push(said("user", made_nothing()));
                sound = conv.len();
                continue;
            }
            if (itself || before.is_some() || !makes.is_empty()) && turn.used.is_empty() && !reminded && round < MAX_TOOL_ROUNDS {
                // Coder 7B asked for the sounds, got their guide, and said that it can't make sounds.
                reminded = true;
                turn.process_log.push("The model had its backpack and didn't use it, so Lab asked it again".into());
                conv.push(said("assistant", comp.content));
                conv.push(said("user", "Here you don't answer in words: CGRM does the work, and you only write its commands. Write the ones for my question in <cgrm>[...]</cgrm>, as in the examples, and STOP."));
                sound = conv.len();
                continue;
            }
            turn.process_log.push("The model answered without writing commands".into());
            if let Some(answer) = &before {
                return settle(&work, answer, turn, on_event);
            }
            on_event(ProgressEvent::StreamDelta(clean.clone()));
            let status = turn.used_status();
            return Ok(turn.finish(clean, status, question));
        };
        let written = match read {
            Ok(written) => written,
            Err(err) => {
                turn.unreadable(round, comp.content.clone(), &err);
                on_event(ProgressEvent::ProcessStep(format!("The commands could not be read: {err}")));
                if round < MAX_TOOL_ROUNDS {
                    // Without the text that failed: a small model that sees it copies it again.
                    if let Some(last) = conv.last_mut() {
                        last.content = format!(
                            "{}\n\n(Your last commands could not be read. {err} Write only <cgrm>[{{\"op\":...}}]</cgrm>, a JSON array of commands as in the examples.)",
                            last.content.split("\n\n(Your last commands").next().unwrap_or_default()
                        );
                    }
                    again.temperature = again.temperature.max(RETRY_TEMPERATURE);
                    continue;
                }
                if let Some(answer) = &before {
                    return settle(&work, answer, turn, on_event);
                }
                if turn.made_nothing() {
                    return answer_alone(cfg, history, prompt, turn, cancel, on_event);
                }
                conv.push(said("assistant", comp.content));
                conv.push(said("user", "I couldn't read that. Answer my question with the results that you already have, in its SAME language. Do NOT emit tags or commands."));
                break;
            }
        };
        if written.iter().any(|w| w.mended) {
            let note = "Lab mended the brackets or quotes that the model missed in its commands".to_string();
            turn.process_log.push(note.clone());
            on_event(ProgressEvent::ProcessStep(note));
        }
        let mut all_cmds: Vec<Value> = written.into_iter().flat_map(|w| w.commands).collect();

        if let Some(answer) = before.as_ref().filter(|_| all_cmds.is_empty()) {
            return settle(&work, answer, turn, on_event);
        }
        if all_cmds.is_empty() {
            let s = "The model needs no more commands".to_string();
            turn.process_log.push(s.clone());
            on_event(ProgressEvent::ProcessStep(s));
            conv.push(ChatMsg {
                role: "assistant".into(),
                content: comp.content,
            });
            conv.push(ChatMsg {
                role: "user".into(),
                content: "Then write the answer now, in the SAME language as my question, with the results above if there are any. Do NOT emit tags or commands.".to_string() + &still_doubtful(doubt.as_deref()),
            });
            break;
        }

        // The sheet runs every command that worked, and a corrected one takes the place of the doubtful one.
        if doubted.is_some() {
            for (i, _) in doubts_of_last(registry, &turn.trace, question) {
                turn.trace.last_mut().unwrap().results[i] = json!({"ok": false, "code": "REPLACED", "error": "The model wrote this command again."});
            }
        }

        let t_exec = Instant::now();
        let mut step_results = Vec::with_capacity(all_cmds.len());
        let mut had_error = false;
        let mut round_canvas_ms = 0.0;
        turn.ctx.start_round();
        let solids = all_cmds.iter().filter(|c| c["op"] == "solid").count();
        let asked_for = all_cmds.clone();
        for cmd in &mut all_cmds {
            if cmd["op"] == "assert" && cmd["o"].is_array() && !gives_unit(question, cmd["unit"].as_str().unwrap_or_default()) {
                cmd.as_object_mut().unwrap().remove("unit");
            }
            let op_name = cmd.get("op").and_then(|o| o.as_str()).unwrap_or("");
            let owner = registry.owner(op_name).filter(|id| active_ids.contains(id));
            on_event(ProgressEvent::Stage(match owner {
                Some("canvas") => "drawing",
                Some("sci") | None => "calculating",
                Some("logic") => "checking",
                Some(_) => "making",
            }));
            let t_cmd = Instant::now();
            let mut res = registry.dispatch_command(&mut turn.ctx, &active_ids, cmd);
            let better = res.as_object_mut().and_then(|r| r.remove("written"));
            let ok = res["ok"].as_bool().unwrap_or(false);
            let kind = res.get("kind").and_then(|k| k.as_str()).unwrap_or("");
            if !ok {
                had_error = true;
            } else if matches!(kind, "canvas" | "figure") {
                turn.uses("canvas");
                let ms = t_cmd.elapsed().as_secs_f64() * 1000.0;
                round_canvas_ms += ms;
                turn.canvas_ms += ms;
                let done_msg = format!("CGRM-Canvas drew the {kind} in {ms:.1} ms");
                turn.process_log.push(done_msg.clone());
                on_event(ProgressEvent::ProcessStep(done_msg));
                match (kind, &turn.ctx.latest_canvas, &turn.ctx.latest_figure) {
                    ("canvas", Some((_, _, render)), _) => {
                        on_event(ProgressEvent::LiveCanvas { render: render.clone() });
                    }
                    ("figure", _, Some(drawn)) => {
                        on_event(ProgressEvent::LiveFigure(figure_outcome(drawn.clone())));
                    }
                    _ => {}
                }
            } else if matches!(op_name, "assert" | "eval" | "query" | "state") {
                turn.uses("sci");
                if op_name == "eval" {
                    turn.verified_math = Some(res.clone());
                    on_event(ProgressEvent::LiveMath(res.clone()));
                    let m_msg = format!("CGRM-Sci calculated a {kind} result");
                    turn.process_log.push(m_msg.clone());
                    on_event(ProgressEvent::ProcessStep(m_msg));
                }
            } else if let Some(id) = owner {
                turn.uses(id);
                let msg = format!("CGRM {id} answered: {}", res["verdict"].as_str().unwrap_or(kind));
                turn.process_log.push(msg.clone());
                on_event(ProgressEvent::ProcessStep(msg));
            }
            if ok && op_name == "solid" && cmd.get("parts").is_none() && solids > 1 {
                res["note"] = json!("Built apart from the other solids, so whether they fit or collide was NOT checked. For that, send one command with \"parts\".");
            }
            if let Some(code) = better {
                let note = "Lab corrected how a command was written".to_string();
                turn.process_log.push(note.clone());
                on_event(ProgressEvent::ProcessStep(note));
                cmd["code"] = code;
            }
            step_results.push(res);
        }
        let step_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        turn.kernel_ms += (step_ms - round_canvas_ms).max(0.0);
        let res_json = for_the_model(&step_results);
        let same_mistake = had_error && asked_for == failed;
        failed = asked_for;
        turn.trace.push(TraceStep {
            round,
            raw_block: blocks.join("\n"),
            commands: all_cmds,
            results: step_results,
            kernel_ms: (step_ms * 1000.0).round() / 1000.0,
        });

        if same_mistake {
            // One copy of a mistake is enough to correct it, and two teach it.
            conv.truncate(sound);
        }
        conv.push(ChatMsg {
            role: "assistant".into(),
            content: comp.content,
        });
        doubt = turn.trace.last().and_then(|step| {
            if !had_error && step.commands.iter().all(|c| c["op"] == "assert") {
                return Some("These commands only declare the values, and nothing is calculated: add an eval with the formula of what I ask for.".to_string());
            }
            doubts_of_last(registry, &turn.trace, question).into_iter().next().map(|(_, d)| d.text).or_else(|| left_out(&step.results))
        });
        if had_error && round < MAX_TOOL_ROUNDS {
            let retry_msg = format!("The engine refused a command in round {round}, so the model corrects it");
            turn.process_log.push(retry_msg.clone());
            on_event(ProgressEvent::ProcessStep(retry_msg));
            // A wrong formula that the engine accepts goes in the same message, or the model would only mend the rest.
            // A name that a refused command gave is still there, so its factor would go on in the next one.
            let refused = turn.trace.last().into_iter().flat_map(|s| s.commands.iter().zip(&s.results)).filter(|(_, r)| r["ok"] == false);
            let factor = refused.filter_map(|(c, _)| by_hand(c["code"].as_str().filter(|_| c["op"] == "eval")?, question)).next();
            let also = doubt.clone().or(factor).map_or(String::new(), |why| format!(" Besides, {why}"));
            doubted = doubt.clone().or(doubted);
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "<res>{res_json}</res>\nOne or more commands returned ok=false.{}{also} Emit a corrected <cgrm>[...]</cgrm> JSON array with all the commands, and STOP.",
                    if same_mistake { " These are the SAME commands as before, and they fail in the same way: change what \"error\" says." } else { "" }
                ),
            });
            if same_mistake {
                again.temperature = again.temperature.max(RETRY_TEMPERATURE);
            }
            continue;
        } else if let Some(answer) = before.as_ref().filter(|_| had_error) {
            return settle(&work, answer, turn, on_event);
        } else if round == MAX_TOOL_ROUNDS && turn.made_nothing() {
            return answer_alone(cfg, history, prompt, turn, cancel, on_event);
        } else if had_error {
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "<res>{res_json}</res>\nThe last round returned an error (ok=false). In the SAME language as my question, answer with the results that you have, and say in plain words what CGRM could not do. What is missing you can work out yourself, step by step, if you say that CGRM didn't check it. Do NOT emit tags or commands.{}",
                    still_doubtful(doubt.as_deref())
                ),
            });
            break;
        }
        if let Some(why) = doubt.clone().filter(|_| doubt != doubted && round < MAX_TOOL_ROUNDS) {
            doubted = Some(why.clone());
            let note = format!("Lab doubts a command and asks the model again: {why}");
            turn.process_log.push(note.clone());
            on_event(ProgressEvent::ProcessStep(note));
            conv.push(said("user", format!(
                "<res>{res_json}</res>\n{why} Send all the commands again, corrected, in <cgrm>[...]</cgrm> and STOP. If they were right as they are, write only <cgrm>[]</cgrm>."
            )));
            sound = conv.len();
            continue;
        }
        let missing = not_made(&makes, &turn.used, routed).filter(|_| !reminded && round < MAX_TOOL_ROUNDS);
        if let Some(thing) = missing {
            reminded = true;
            let note = format!("No command made the {thing}, so Lab asks the model for it");
            turn.process_log.push(note.clone());
            on_event(ProgressEvent::ProcessStep(note));
            conv.push(said("user", format!(
                "<res>{res_json}</res>\nIf my question also asks for a {thing}, no command has made it yet: send it now in <cgrm>[...]</cgrm> and STOP. If it doesn't, write only <cgrm>[]</cgrm>."
            )));
            sound = conv.len();
        } else if let Some(answer) = &before {
            return settle(&work, answer, turn, on_event);
        } else {
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "Results of the CGRM engine:\n<res>{res_json}</res>\nNow answer me in the SAME language as my question. Start with the answer itself, without repeating my question, and then add what helps to understand it (theory, equations or steps if I asked for them). Use ONLY the numbers, units and verdicts above, and don't list the ones that I didn't ask for. The results are only about the commands as you wrote them: if they left out a part of my question, work that part out yourself and say that CGRM didn't check it. Do NOT emit <cgrm> or <res> tags.{}{}{}",
                    // Small models speak of the letters of their own formula, and of the question of an example.
                    if turn.used.contains(&"audio") { " For the sound, tell me in everyday words what I hear and why it sounds like that, with no names of fields and no letters of your formula." } else { "" },
                    if prompt.chars().count() < 200 { format!(" My question was: {prompt}") } else { String::new() },
                    still_doubtful(doubt.as_deref())
                ),
            });
            break;
        }
    }

    // Stream final synthesis turn
    let synth_msg = "The model writes the explanation".to_string();
    turn.process_log.push(synth_msg.clone());
    on_event(ProgressEvent::Stage("writing"));
    on_event(ProgressEvent::ProcessStep(synth_msg));
    let final_comp = ask(cfg, &conv, EXPLANATION, None, cancel, on_event)?;
    turn.add_completion(&final_comp);

    let reply = sanitize_visible_reply(&final_comp.content);
    let status = match turn.used_status() {
        TurnStatus::NotUsed if reply.is_empty() => TurnStatus::OnlyThought,
        status => status,
    };
    Ok(turn.finish(reply, status, question))
}

/// Ends a question that the model answered alone first. If CGRM gives something else, the model says which of the two
/// reads the question right: its commands can be as wrong as its answer, so the sheet shows both.
fn settle(work: &Work, answer: &str, mut turn: Turn, on_event: &mut dyn FnMut(ProgressEvent)) -> Result<TurnOutcome, String> {
    let (commands, results) = turn.ran();
    let doubts = work.registry.doubts(&commands, &results, work.question);
    let agreed = agree(answer, &commands, &results, work.question, !doubts.is_empty());
    turn.process_log.push(match agreed.state {
        Agreement::Checked => "CGRM gives the same as the answer".into(),
        Agreement::Part => "CGRM gives the same as a part of the answer".into(),
        Agreement::Differs => "CGRM gives something else, so the model looks at both".into(),
        Agreement::Unchecked => "CGRM could not check the answer".into(),
    });
    let mut answered = Answered::alone(answer);
    if agreed.state == Agreement::Differs {
        on_event(ProgressEvent::Stage("revising"));
        let doubt = doubts.first().map_or(String::new(), |(_, d)| format!(" Lab has a doubt about the commands: {}", d.text));
        let mut msgs = work.history.to_vec();
        msgs.push(said("user", work.prompt));
        msgs.push(said("assistant", answer));
        msgs.push(said("user", format!(
            "To check that answer, these commands ran in CGRM:\n<cgrm>{}</cgrm>\n<res>{}</res>\nThe result isn't in your answer. CGRM calculates well, but the commands can be wrong, and so can your answer: read my question again and find which of the two does what it asks.{doubt} Tell me in six lines at most, in the SAME language as my question: first the right answer, with its number and its unit, and then what was wrong in the other one, in everyday words. Do NOT emit tags, commands or JSON.",
            json!(commands), for_the_model(&results)
        )));
        match ask(work.cfg, &msgs, REVISION, None, work.cancel, on_event) {
            Ok(comp) => {
                turn.add_completion(&comp);
                let text = sanitize_visible_reply(&comp.content);
                if !text.is_empty() {
                    answered.corrected = takes_it(&text, &agreed, &commands, &results, work.question);
                    answered.revision = Some(text);
                }
            }
            Err(why) => turn.process_log.push(format!("The check stopped: {why}")),
        }
    }
    Ok(turn.end_with(answered, work.question))
}

/// When no command gave a result, the person still has a question. The model answers it as it would with no backpack,
/// without the guides and the errors in front, and the sheet says that nobody checked it.
fn answer_alone(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    mut turn: Turn,
    cancel: &Arc<AtomicBool>,
    on_event: &mut dyn FnMut(ProgressEvent),
) -> Result<TurnOutcome, String> {
    let note = "CGRM gave no result for it, so the model answers alone".to_string();
    turn.process_log.push(note.clone());
    on_event(ProgressEvent::Stage("writing"));
    on_event(ProgressEvent::ProcessStep(note));
    let mut msgs = history.to_vec();
    msgs.push(said("user", prompt));
    let comp = ask(cfg, &msgs, ALONE, None, cancel, on_event)?;
    turn.add_completion(&comp);
    let reply = sanitize_visible_reply(&comp.content);
    // Values that the engine only took are no use of it.
    turn.used.clear();
    let status = if reply.is_empty() { TurnStatus::OnlyThought } else { turn.used_status() };
    Ok(turn.finish(reply, status, &conversation(history, prompt)))
}

fn pct_delta(baseline: u64, with_cgrm: u64) -> Option<f64> {
    if baseline == 0 {
        return None;
    }
    let diff = (with_cgrm as f64 - baseline as f64) / (baseline as f64) * 100.0;
    Some((diff * 10.0).round() / 10.0)
}

/// Writes the explanation again for results that the person changed in the sheet. The model asks for nothing here.
pub fn explain_again<F: FnMut(ProgressEvent)>(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    commands: &[Value],
    results: &[Value],
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Result<CompletionResult, String> {
    let mut conv = history.to_vec();
    let json = |v: &[Value]| serde_json::to_string(v).unwrap_or_default();
    let user = |content: String| ChatMsg { role: "user".into(), content };
    conv.push(user(prompt.to_string()));
    conv.push(ChatMsg { role: "assistant".into(), content: format!("<cgrm>{}</cgrm>", json(commands)) });
    conv.push(user(format!(
        "I changed the data or the statements, so these commands and results replace the ones of the question:\n<cgrm>{}</cgrm>\n<res>{}</res>\nWrite the explanation for them, in the SAME language as my question, using ONLY the numbers, units and verdicts above. Do NOT emit <cgrm> or <res> tags.",
        json(commands),
        json(results)
    )));
    on_event(ProgressEvent::Stage("writing"));
    let mut done = ask(cfg, &conv, EXPLANATION, None, cancel, &mut on_event)?;
    done.content = sanitize_visible_reply(&done.content);
    // An empty text would take the place of the explanation that is there.
    if done.content.is_empty() {
        return Err("The model wrote no explanation.".into());
    }
    Ok(done)
}

#[allow(clippy::too_many_arguments)]
pub fn run_compare(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    given: &[Value],
    toggles: &ModuleToggles,
    registry: &Arc<ModuleRegistry>,
    cancel: &Arc<AtomicBool>,
    tx: Sender<ProgressEvent>,
) {
    let cfg_off = cfg.clone();
    let hist_off = history.to_vec();
    let prompt_off = prompt.to_string();
    let reg_off = Arc::clone(registry);
    let cancel_off = Arc::clone(cancel);
    let tx_off = tx.clone();

    let t_off = thread::spawn(move || {
        let off_toggles = ModuleToggles {
            sci: false,
            canvas: false,
            mode: RoutingMode::Off,
            ..Default::default()
        };
        let res = run_turn(&cfg_off, &hist_off, &prompt_off, &off_toggles, &reg_off, &cancel_off, |ev| {
            if let ProgressEvent::StreamDelta(d) = ev {
                let _ = tx_off.send(ProgressEvent::CompareDelta { is_on: false, text: d });
            }
        });
        if res.is_err() {
            cancel_off.store(true, Ordering::Relaxed);
        }
        res
    });

    let cfg_on = cfg.clone();
    let hist_on = history.to_vec();
    let prompt_on = prompt.to_string();
    let given_on = given.to_vec();
    let mut on_toggles = toggles.clone();
    if on_toggles.mode == RoutingMode::Off {
        on_toggles.mode = RoutingMode::Auto;
    }
    let reg_on = Arc::clone(registry);
    let cancel_on = Arc::clone(cancel);
    let tx_on = tx.clone();

    let t_on = thread::spawn(move || {
        let res = run_turn_with(&cfg_on, &hist_on, &prompt_on, &given_on, &on_toggles, &reg_on, &cancel_on, |ev| {
            if let ProgressEvent::StreamDelta(d) = ev {
                let _ = tx_on.send(ProgressEvent::CompareDelta { is_on: true, text: d });
            }
        });
        if res.is_err() {
            cancel_on.store(true, Ordering::Relaxed);
        }
        res
    });

    let res_off = t_off.join().unwrap_or_else(|_| Err("Baseline thread panicked.".into()));
    let res_on = t_on.join().unwrap_or_else(|_| Err("Backpack thread panicked.".into()));

    let outcome = match (res_off, res_on) {
        (Ok(off), Ok(on)) => {
            let cgrm_used = matches!(on.status, TurnStatus::CgrmUsed(_));
            let total_delta = if cgrm_used {
                pct_delta(off.usage.total_tokens, on.usage.total_tokens)
            } else {
                None
            };
            let out_delta = if cgrm_used {
                pct_delta(off.usage.completion_tokens, on.usage.completion_tokens)
            } else {
                None
            };
            let off_check = on.number_check.is_some().then(|| check_reply(&off.reply, &on.trace, &conversation(history, prompt)));
            Ok(CompareOutcome {
                off,
                on,
                off_check,
                total_token_delta_pct: total_delta,
                out_token_delta_pct: out_delta,
            })
        }
        (Err(e), _) | (_, Err(e)) => Err(e),
    };
    let _ = tx.send(ProgressEvent::CompareDone(outcome));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    fn spawn_scripted_server(responses: Vec<(bool, String, u64, u64)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let reqs_c = Arc::clone(&reqs);
        let queue = Arc::new(Mutex::new(responses));
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut s = stream;
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = s.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let cl = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(tot) = expected_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw).to_string();
                reqs_c.lock().unwrap().push(req);
                let next = {
                    let mut q = queue.lock().unwrap();
                    if q.is_empty() {
                        (false, "done".to_string(), 10, 5)
                    } else {
                        q.remove(0)
                    }
                };
                let (as_sse, text, pt, ct) = next;
                let resp = if as_sse {
                    let c_json = serde_json::to_string(&text).unwrap();
                    let body = format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":{c_json}}}}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{pt},\"completion_tokens\":{ct},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        pt + ct
                    );
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    let body = json!({
                        "choices": [{"message": {"role": "assistant", "content": text}}],
                        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                    })
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
            }
        });
        (format!("http://{addr}/v1"), reqs)
    }

    /// A server whose model thinks whatever it is asked. Each answer is its thinking, its text and why it ended.
    fn thinking_server(answers: Vec<(&'static str, &'static str, &'static str)>) -> (EndpointConfig, Arc<Mutex<Vec<Value>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let asked_c = Arc::clone(&asked);
        thread::spawn(move || {
            let mut answers = answers.into_iter();
            for mut s in listener.incoming().flatten() {
                let (mut raw, mut piece) = (Vec::new(), [0u8; 4096]);
                let body = loop {
                    let n = s.read(&mut piece).unwrap_or(0);
                    raw.extend_from_slice(&piece[..n]);
                    let at = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                    if let Some(body) = at.and_then(|at| serde_json::from_slice::<Value>(&raw[at..]).ok()) {
                        break body;
                    }
                    if n == 0 {
                        break Value::Null;
                    }
                };
                let (thinks, says, ends) = answers.next().unwrap_or(("", "done", "stop"));
                asked_c.lock().unwrap().push(body);
                let sse = format!(
                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                    json!({"choices": [{"delta": {"reasoning_content": thinks}}]}),
                    json!({"choices": [{"delta": {"content": says}, "finish_reason": ends}]})
                );
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}", sse.len());
            }
        });
        (EndpointConfig { base_url: format!("http://{addr}/v1"), ..Default::default() }, asked)
    }

    /// The flow of a question that only asks to make something, and the one of before: the commands go first.
    fn orders() -> ModuleToggles {
        ModuleToggles { first: false, ..Default::default() }
    }

    fn turn_of(cfg: &EndpointConfig, prompt: &str) -> TurnOutcome {
        let (reg, cancel) = (ModuleRegistry::default_scientific(), Arc::new(AtomicBool::new(false)));
        run_turn(cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("a turn")
    }

    #[test]
    fn a_model_that_runs_out_of_space_thinking_gets_a_second_chance() {
        let commands = r#"<cgrm>[{"op":"eval","code":"6 * 7"}]</cgrm>"#;
        let (cfg, asked) = thinking_server(vec![("First I assert, then ñ I evaluate 6 * 7.", "", "length"), ("Ok.", commands, "stop"), ("It is 42.", "42.", "stop")]);
        let out = turn_of(&cfg, "Compute 6 * 7");
        assert_eq!((out.status, out.reply.as_str()), (TurnStatus::CgrmUsed(vec!["sci".into()]), "42."));
        assert!(out.thinking.contains("First I assert") && out.process_log.iter().any(|l| l == ONLY_THOUGHT));
        let asked = asked.lock().unwrap();
        assert_eq!(asked[0]["chat_template_kwargs"]["enable_thinking"], false);
        assert!(asked[0]["max_tokens"].as_u64().unwrap() > 4096, "room for a model that thinks anyway");
        let last = |i: usize| asked[i]["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_string();
        assert!(last(1).starts_with("Compute 6 * 7") && last(1).contains("I evaluate 6 * 7."));
        assert!(!last(2).contains("Your notes"), "the notes are for that time only");
    }

    #[test]
    fn a_model_that_only_thinks_is_told_as_it_is() {
        for answers in [vec![("Let me think.", "", "length"), ("Let me think more.", "", "length")], vec![("", "I need to assert the values first", "length"), ("", "and then I need to", "length")]] {
            let (cfg, asked) = thinking_server(answers);
            let out = turn_of(&cfg, "Compute 6 * 7");
            assert_eq!((out.status, out.reply.as_str()), (TurnStatus::OnlyThought, ""));
            assert_eq!(asked.lock().unwrap().len(), 2);
        }
        let (cfg, _) = thinking_server(vec![("Easy.", "It is 42.", "stop")]);
        let out = turn_of(&cfg, "Compute 6 * 7");
        assert_eq!((out.status, out.reply.as_str()), (TurnStatus::NotUsed, "It is 42."));
        assert_eq!(tail("añb", 2), "b");
    }

    #[test]
    fn what_was_calculated_is_explained_when_a_correction_never_comes() {
        let fit = r#"<cgrm>[{"op":"assert","s":"x","r":"v","o":[1,2,3,4]},{"op":"assert","s":"y","r":"v","o":[2.1,3.9,6.2,7.8]},{"op":"eval","code":"f = fit_line(x, y)"}]</cgrm>"#;
        let (cfg, _) = thinking_server(vec![("", fit, "stop"), ("Hmm.", "", "length"), ("Hmm.", "", "length"), ("", "The slope is 1.94.", "stop")]);
        let out = turn_of(&cfg, "Plot x = 1, 2, 3, 4; y = 2.1, 3.9, 6.2, 7.8 with its line");
        assert_eq!((out.status, out.reply.as_str()), (TurnStatus::CgrmUsed(vec!["sci".into()]), "The slope is 1.94."));
    }

    #[test]
    fn test_passive_bypass_zero_system_injection() {
        let (base, reqs) = spawn_scripted_server(vec![(true, "Entropy measures disorder.".into(), 20, 6)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "What is entropy in one sentence?", &orders(), &reg, &cancel, |_| {}).expect("passive");
        assert_eq!(out.status, TurnStatus::PassiveBypassed);
        assert_eq!(out.usage.total_tokens, 26);
        let captured = reqs.lock().unwrap();
        assert!(!captured[0].contains("assert"), "no commands to learn");
        assert!(captured[0].contains("- audio: makes a sound"), "it knows what there is");
        let (base, reqs) = spawn_scripted_server(vec![(true, "Entropy measures disorder.".into(), 20, 6)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let off = ModuleToggles { mode: RoutingMode::Off, ..Default::default() };
        run_turn(&cfg, &[], "What is entropy in one sentence?", &off, &reg, &cancel, |_| {}).expect("off");
        assert!(!reqs.lock().unwrap()[0].contains("CGRM"), "alone is alone");
    }

    #[test]
    fn a_question_that_no_command_solves_still_gets_an_answer() {
        let bad = r#"<cgrm>[{"op":"assert","s":"x","r":"v","o":3},{"op":"eval","code":"wobble(x)"}]</cgrm>"#;
        let (base, reqs) = spawn_scripted_server(vec![
            (false, bad.into(), 400, 60), (false, bad.replace("wobble", "wibble"), 400, 60), (false, bad.into(), 400, 60), (true, "Step by step, it is 12.".into(), 30, 20),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let out = run_turn(&cfg, &[], "Calculate the wobble of 3.", &orders(), &ModuleRegistry::default_scientific(), &Arc::new(AtomicBool::new(false)), |_| {}).expect("an answer");
        assert_eq!((out.reply.as_str(), &out.status), ("Step by step, it is 12.", &TurnStatus::NotUsed), "{:?}", out.process_log);
        assert!(out.number_check.is_none());
        let asked = reqs.lock().unwrap();
        assert!(!asked[3].contains("<cgrm>") && !asked[3].contains("wobble(x)"), "the last one goes with no guide and no errors");
    }

    #[test]
    fn a_model_that_has_its_backpack_and_refuses_is_asked_again() {
        let tone = r#"<cgrm>[{"op":"audio","duration_s":1,"math_code":"s = 0.5*exp(-5*t)*sin(tau*900*t); l = s; r = s"}]</cgrm>"#;
        let (base, reqs) = spawn_scripted_server(vec![
            (true, "need audio".into(), 90, 6), (false, "I'm a text assistant and I can't make sounds.".into(), 400, 60), (false, tone.into(), 500, 60),
            (true, "A short high note that fades.".into(), 600, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let out = run_turn(&cfg, &[], "Imagine a drop that falls in a cave. Do it.", &orders(), &ModuleRegistry::default_scientific(), &Arc::new(AtomicBool::new(false)), |_| {}).expect("asked again");
        assert_eq!((out.reply.as_str(), &out.status), ("A short high note that fades.", &TurnStatus::CgrmUsed(vec!["audio".into()])), "{:?}", out.process_log);
        assert!(reqs.lock().unwrap()[2].contains("you only write its commands"));
    }

    #[test]
    fn a_model_can_ask_for_a_backpack_that_the_words_did_not_call() {
        let tone = r#"<cgrm>[{"op":"audio","duration_s":1,"math_code":"s = 0.5*exp(-5*t)*sin(tau*900*t); l = s; r = s"}]</cgrm>"#;
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        for first in ["<cgrm>need audio</cgrm>", "need audio", tone] {
            let (base, reqs) = spawn_scripted_server(vec![(true, first.into(), 90, 6), (false, tone.into(), 400, 60), (true, "A short high note that fades.".into(), 500, 12)]);
            let cfg = EndpointConfig { base_url: base, ..Default::default() };
            let mut shown = String::new();
            let out = run_turn(&cfg, &[], "Imagine a drop that falls in a cave. Do it.", &orders(), &reg, &cancel, |e| {
                if let ProgressEvent::StreamDelta(text) = e {
                    shown.push_str(&text);
                }
            })
            .expect("asked for");
            assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["audio".into()]), "{:?}", out.process_log);
            assert_eq!((out.reply.as_str(), shown.as_str()), ("A short high note that fades.", "A short high note that fades."));
            assert!(out.process_log.iter().any(|l| l == "The model asked for a backpack: audio"));
            let captured = reqs.lock().unwrap();
            assert!(captured[1].contains("Makes a sound and measures it") && !captured[0].contains("Makes a sound and measures it"), "only then it gets the guide");
        }
    }

    #[test]
    fn test_multi_round_self_correction_and_token_sum() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"},{"op":"assert","s":"t","r":"v","o":2,"unit":"s"},{"op":"eval","code":"d+t"}]</cgrm>"#.into(), 50, 30),
            (false, r#"<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"},{"op":"assert","s":"t","r":"v","o":2,"unit":"s"},{"op":"eval","code":"d/t"}]</cgrm>"#.into(), 90, 28),
            (true, "Verified velocity is 5 m/s.".into(), 130, 10),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute d = 10 m, t = 2 s velocity", &orders(), &reg, &cancel, |_| {}).expect("self-correct");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into()]));
        assert_eq!(out.usage.prompt_tokens, 270);
        assert_eq!(out.usage.completion_tokens, 68);
        assert_eq!(out.usage.total_tokens, 338);
        assert_eq!(out.verified_math.as_ref().unwrap()["unit"], "m/s");
    }

    #[test]
    fn test_combined_sci_and_canvas_turn() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"rad","r":"v","o":0.35},{"op":"eval","code":"2*pi*rad"},{"op":"canvas","code":"c=circle(x,y,0,0,rad); r=c; g=c*0.8; b=0.2"}]</cgrm>"#.into(), 60, 40),
            (true, "Circumference computed and circle drawn.".into(), 110, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute 2*pi*0.35 and draw the circle", &orders(), &reg, &cancel, |_| {}).expect("combined");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into(), "canvas".into()]));
        assert!(out.verified_math.is_some());
        assert!(out.canvas_render.is_some());
    }

    #[test]
    fn test_truncated_cgrm_json_surfaces_error() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"canvas","code":"r=x"#.into(), 60, 450),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Draw the solar system", &orders(), &reg, &cancel, |_| {}).expect("trunc");
        assert!(matches!(out.status, TurnStatus::CompilerTruncated(_)));
        assert!(!out.trace.is_empty());
    }

    #[test]
    fn commands_that_cannot_be_read_get_a_second_chance() {
        let (base, reqs) = spawn_scripted_server(vec![
            (false, "<cgrm>[A is a knave and B is a knight.]</cgrm>".into(), 40, 12),
            (false, r#"<cgrm>[{"op":"sat","formula":"(A <-> !B) && (B <-> (A && B))"]</cgrm>"#.into(), 90, 30),
            (true, "A is a knight and B a knave.\n<cgrm>[{\"op\":\"sat\"}]</cgrm>".into(), 110, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = "Knights tell the truth and knaves lie. A says: B is a knave. B says: we are both knights. What are they?";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("second chance");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["logic".into()]));
        assert_eq!((out.rounds, out.reply.as_str()), (3, "A is a knight and B a knave."));
        assert!(out.process_log.iter().any(|l| l.contains("mended the brackets")));
        let sent = reqs.lock().unwrap();
        assert!(sent[1].contains("There is no command in it") && !sent[1].contains("A is a knave and B is a knight") && sent[1].contains("\"temperature\":0.5"));
    }

    #[test]
    fn a_doubtful_command_is_asked_again_and_replaced() {
        let car = |code: &str| format!(r#"<cgrm>[{{"op":"assert","s":"d","r":"v","o":120,"unit":"km"}},{{"op":"assert","s":"t","r":"v","o":100,"unit":"min"}},{{"op":"eval","code":"{code}"}}]</cgrm>"#);
        let (base, reqs) = spawn_scripted_server(vec![(false, car("d*1000/(t*60)"), 60, 40), (false, car("d/t"), 90, 40), (true, "20 m/s.".into(), 110, 12)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "A car goes 120 km in 100 min. What is its speed in m/s?", &orders(), &reg, &cancel, |_| {}).expect("car");
        assert_eq!(out.verified_math.unwrap()["value"].as_f64().unwrap().round(), 20.0);
        assert_eq!((out.trace[0].results[2]["code"].as_str(), out.trace[1].results[2]["ok"].as_bool()), (Some("REPLACED"), Some(true)));
        assert!(reqs.lock().unwrap()[1].contains("The formula has 1000"));
    }

    #[test]
    fn a_formula_of_another_law_is_asked_again() {
        let pendulum = |formula: &str| format!(r#"<cgrm>[{{"op":"assert","s":"L","r":"v","o":[0.4,0.7,1.0],"unit":"m"}},{{"op":"assert","s":"T","r":"v","o":[1.27,1.68,2.01],"unit":"s"}},{{"op":"eval","code":"f = fit_line(L, T**2)"}},{{"op":"eval","code":"{formula}"}}]</cgrm>"#);
        let prompt = "A pendulum: L = 0.4, 0.7, 1.0 m and T = 1.27, 1.68, 2.01 s. Fit a line to T**2 against L and find g.";
        let ask = |second: String| {
            let (base, reqs) = spawn_scripted_server(vec![(false, pendulum("g = 2/f_slope"), 60, 40), (false, second, 90, 40), (true, "Done.".into(), 110, 12)]);
            let cfg = EndpointConfig { base_url: base, ..Default::default() };
            let reg = ModuleRegistry::default_scientific();
            let cancel = Arc::new(AtomicBool::new(false));
            let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("pendulum");
            assert!(reqs.lock().unwrap()[1].contains("the law of a pendulum"));
            let commands: Vec<Value> = out.trace.iter().flat_map(|s| s.commands.iter().zip(&s.results)).filter(|(_, r)| r["ok"] == true).map(|(c, _)| c.clone()).collect();
            (out, crate::sheet::run(&reg, &commands, "", prompt).doubts)
        };
        let (right, doubts) = ask(pendulum("g = 4*pi**2/f_slope"));
        assert!((right.verified_math.unwrap()["value"].as_f64().unwrap() - 9.8).abs() < 0.3);
        assert!(doubts.is_empty(), "{doubts:?}");
        // A model that insists leaves the doubt on the sheet.
        let (_, doubts) = ask("<cgrm>[]</cgrm>".into());
        assert_eq!(doubts, [(3, "doubt_pendulum")]);
    }

    #[test]
    fn a_result_that_nobody_calculated_is_asked_for() {
        let commands = |g: &str| format!(r#"<cgrm>[{{"op":"assert","s":"L","r":"v","o":[0.4,0.7,1.0],"unit":"m"}},{{"op":"assert","s":"T","r":"v","o":[1.27,1.68,2.01],"unit":"s"}},{{"op":"eval","code":"T2 = T**2; f = fit_line(L, T2)"}},{g}{{"op":"figure","code":"plot(L, T2, f); show(g in m/s^2)"}}]</cgrm>"#);
        let (base, reqs) = spawn_scripted_server(vec![(false, commands(""), 60, 40), (false, commands(r#"{"op":"eval","code":"g = 4*pi**2/f_slope"},"#), 90, 40), (true, "Done.".into(), 110, 12)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = "A pendulum: L = 0.4, 0.7, 1.0 m and T = 1.27, 1.68, 2.01 s. Fit a line to T**2 against L, find g and plot it.";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("pendulum");
        assert!(reqs.lock().unwrap()[1].contains("leaves out g, because nothing calculated it. If my question asks for it"));
        assert!((out.verified_math.unwrap()["value"].as_f64().unwrap() - 9.8).abs() < 0.3);
    }

    #[test]
    fn a_wrong_formula_is_told_along_with_an_error() {
        let commands = |g: &str| format!(r#"<cgrm>[{{"op":"assert","s":"L","r":"v","o":[0.4,0.7,1.0],"unit":"m"}},{{"op":"assert","s":"T","r":"v","o":[1.27,1.68,2.01],"unit":"s"}},{{"op":"eval","code":"T2 = T**2; f = fit_line(L, T2)"}},{{"op":"eval","code":"{g}"}},{{"op":"figure","code":"plot(L, T2, f); show(g in m/s^2)"}}]</cgrm>"#);
        let (base, reqs) = spawn_scripted_server(vec![(false, commands("g = 4*pi**2*f_slope"), 60, 40), (false, commands("g = 4*pi**2/f_slope"), 90, 40), (true, "Done.".into(), 110, 12)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = "A pendulum: L = 0.4, 0.7, 1.0 m and T = 1.27, 1.68, 2.01 s. Fit a line to T**2 against L, find g and plot it.";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("pendulum");
        let second = reqs.lock().unwrap()[1].clone();
        assert!(second.contains("returned ok=false. Besides, g is an acceleration"), "{second}");
        assert_eq!(out.trace[0].results[3]["code"], "REPLACED");
        assert!(out.figure.is_some() && out.reply == "Done.");
    }

    #[test]
    fn a_doubt_that_the_model_leaves_reaches_the_person() {
        let box_only = r#"<cgrm>[{"op":"solid","material":"pla","root":{"op":"box","size":[50,20,30]}}]</cgrm>"#;
        let (base, reqs) = spawn_scripted_server(vec![(false, box_only.into(), 60, 40), (false, "<cgrm>[]</cgrm>".into(), 90, 4), (true, "30 cm3.".into(), 110, 12)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = "A closed 3D printed PLA box of 50 x 30 x 20 mm has walls of 2 mm. How much plastic does it need?";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("box");
        assert!(reqs.lock().unwrap()[2].contains("One doubt is left"));
        let sheet = crate::sheet::run(&reg, &out.trace[0].commands, &out.reply, prompt);
        assert_eq!(sheet.doubts, [(0, "doubt_hollow")]);
    }

    #[test]
    fn what_only_asks_for_a_thing_is_made_at_once() {
        for asks in ["I want a plain steel cube of 16 mm that I can hold in my hand.", "What do two tones of 300 Hz and 306 Hz sound like together? Make the sound for 5 s.", "Cae una gota en una cueva. Quiero sentirlo con los oídos, no leerlo.", "Haz un taburete."] {
            assert!(only_wants_a_thing(asks, true), "{asks}");
        }
        for asks in ["Make a cube of 20 mm. What is its volume?", "Why does a hollow cylinder roll slower?", "What do two tones of 300 Hz and 306 Hz sound like, and how many beats are there?", "¿Cuánto pesa un cubo de acero de 16 mm?"] {
            assert!(!only_wants_a_thing(asks, true), "{asks}");
        }
        assert!(!only_wants_a_thing("Tell a story about the sea.", false));
    }

    #[test]
    fn units_that_nobody_gave_are_told_apart() {
        let bare = "Fit a line to x = 1, 2, 3 and y = 3.1, 5.2, 6.8.";
        assert!(!gives_unit(bare, "s") && !gives_unit(bare, "cm") && gives_unit(bare, ""));
        assert!(gives_unit("t = 1, 2, 3 s and d = 2.1, 3.9, 6.2 m", "cm"));
        assert!(gives_unit("pressures of 1.1, 1.3 and 1.9 atm", "atm"));
    }

    fn answered_first(prompt: &str, replies: Vec<&str>) -> (TurnOutcome, Agreement, Vec<String>) {
        let (base, reqs) = spawn_scripted_server(replies.into_iter().map(|r| (true, r.to_string(), 20, 10)).collect());
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let out = run_turn(&cfg, &[], prompt, &ModuleToggles::default(), &reg, &Arc::new(AtomicBool::new(false)), |_| {}).expect("an answer");
        let session = crate::storage::ChatSession { id: "s".into(), title: String::new(), turns: vec![crate::storage::StoredTurn::new(prompt.into(), out.clone())], calculations: Vec::new() };
        let agreed = crate::sheet::open(&reg, &session, 0).unwrap().agreement.expect("an answer that went first");
        let reqs = reqs.lock().unwrap().clone();
        (out, agreed.state, reqs)
    }

    #[test]
    fn a_model_that_answers_first_keeps_its_answer_and_the_sheet_says_what_it_is_worth() {
        let works = r#"<cgrm>[{"op":"assert","s":"C","r":"v","o":47,"unit":"uF"},{"op":"assert","s":"U","r":"v","o":12,"unit":"V"},{"op":"eval","code":"W = C*U**2/2"}]</cgrm>"#;
        let prompt = "A capacitor of 47 uF is charged to 12 V. How much energy does it store?";
        let (out, state, asked) = answered_first(prompt, vec!["It is 3.4 mJ.", works]);
        assert_eq!((out.reply.as_str(), state, asked.len()), ("It is 3.4 mJ.", Agreement::Checked, 2), "{:?}", out.process_log);
        assert!(!asked[0].contains("cgrm") && asked[1].contains("It is 3.4 mJ.") && asked[1].contains("Nobody has checked that answer"), "alone, and then with its answer in front");

        // The result of CGRM is the answer only if the model says so, and the sheet keeps the other one.
        let (out, state, asked) = answered_first(prompt, vec!["It is 6.8 mJ.", works, "It is 3.384 mJ. I forgot the half."]);
        assert_eq!((out.reply.as_str(), state), ("It is 3.384 mJ. I forgot the half.", Agreement::Differs));
        assert!(asked[2].contains("The result isn't in your answer") && !asked[2].contains("Nobody has checked"));
        assert_eq!(out.answered.map(|a| (a.first, a.corrected)), Some(("It is 6.8 mJ.".into(), true)));
        let (out, state, _) = answered_first(prompt, vec!["It is 6.8 mJ.", works, "It is 6.8 mJ. The commands halve it twice."]);
        assert_eq!((out.reply.as_str(), state), ("It is 6.8 mJ.", Agreement::Differs));
        assert_eq!(out.answered.map(|a| (a.revision.is_some(), a.corrected)), Some((true, false)));

        for nothing in [vec!["It is 3.4 mJ.", "<cgrm>[]</cgrm>"], vec!["It is 3.4 mJ.", "I can't.", "I can't."]] {
            let (out, state, _) = answered_first(prompt, nothing);
            assert_eq!((out.reply.as_str(), state, out.status), ("It is 3.4 mJ.", Agreement::Unchecked, TurnStatus::NotUsed));
        }
    }

    #[test]
    fn a_question_that_also_asks_for_a_thing_gets_it() {
        let cube = r#"<cgrm>[{"op":"solid","material":"pla","root":{"op":"box","size":[20,20,20]}}]</cgrm>"#;
        let (out, state, asked) = answered_first("Haz en 3D un cubo de 20 mm de lado. ¿Qué volumen tiene, en cm3?", vec!["Tiene **8.00 cm³**.", "No puedo hacer piezas.", cube]);
        assert_eq!((state, &out.status), (Agreement::Checked, &TurnStatus::CgrmUsed(vec!["solid".into()])), "{:?}", out.process_log);
        assert!(asked[0].contains("makes the 3D piece for me in another step") && asked[1].contains("must also make the 3D solid"));
    }

    #[test]
    fn stopping_the_check_keeps_the_answer() {
        let (base, _) = spawn_scripted_server(vec![(true, "It is 3.4 mJ.".into(), 20, 10)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let prompt = "A capacitor of 47 uF is charged to 12 V. How much energy does it store?";
        let out = run_turn(&cfg, &[], prompt, &ModuleToggles::default(), &ModuleRegistry::default_scientific(), &cancel, |e| {
            stop.fetch_or(matches!(e, ProgressEvent::Stage("comparing")), Ordering::Relaxed);
        })
        .expect("the answer stays");
        assert_eq!((out.reply.as_str(), out.status), ("It is 3.4 mJ.", TurnStatus::NotUsed));
    }

    #[test]
    fn what_a_question_wants() {
        for only_makes in ["Haz una alarma que pita a 1000 Hz un cuarto de segundo", "Make a 3D mug with a handle.", "Dibuja una casa con un árbol.", "Make the sound of three knocks on a wooden door."] {
            assert!(asks_to_make(only_makes) && !wants_a_value(only_makes), "{only_makes}");
        }
        for both in ["Haz en 3D una caja cerrada y hueca. ¿Cuánto material lleva?", "Plot y = x*exp(-x/2). Where is its highest point?", "Fit a line, find g and plot it."] {
            assert!(asks_to_make(both) && wants_a_value(both), "{both}");
        }
        for value in ["An ambulance at 1000 Hz comes at 30 m/s. What frequency do I hear?", "How do you make bread rise? What is it?", "¿Cuánto pesa una placa de 60 x 40 x 8 mm?"] {
            assert!(!asks_to_make(value) && wants_a_value(value), "{value}");
        }
    }

    #[test]
    fn a_forgotten_plot_is_asked_for_once() {
        let fit = r#"<cgrm>[{"op":"assert","s":"x","r":"v","o":[1,2,3,4]},{"op":"assert","s":"y","r":"v","o":[2.1,3.9,6.2,7.8]},{"op":"eval","code":"f = fit_line(x, y)"}]</cgrm>"#;
        let prompt = "Dibuja la gráfica de x = 1, 2, 3, 4; y = 2.1, 3.9, 6.2, 7.8 con su recta";
        for (second, drawn) in [(r#"<cgrm>[{"op":"figure","code":"plot(x, y, f)"}]</cgrm>"#, true), ("<cgrm>[]</cgrm>", false)] {
            let (base, _) = spawn_scripted_server(vec![(false, fit.into(), 60, 40), (false, second.into(), 90, 20), (true, "Listo.".into(), 110, 12)]);
            let cfg = EndpointConfig { base_url: base, ..Default::default() };
            let reg = ModuleRegistry::default_scientific();
            let cancel = Arc::new(AtomicBool::new(false));
            let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("plot");
            assert_eq!((out.figure.is_some(), out.rounds, out.reply.as_str()), (drawn, 3, "Listo."));
        }
    }

    #[test]
    fn test_compare_honest_token_deltas() {
        let (base, _) = spawn_scripted_server(vec![
            (true, "Passive reply 1".into(), 20, 40),
            (true, "Passive reply 2".into(), 20, 40),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = Arc::new(ModuleRegistry::default_scientific());
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let toggles = ModuleToggles { sci: true, canvas: true, mode: RoutingMode::Auto, ..Default::default() };
        run_compare(&cfg, &[], "What is entropy?", &[], &toggles, &reg, &cancel, tx);
        let done = rx
            .into_iter()
            .find_map(|e| match e {
                ProgressEvent::CompareDone(r) => Some(r),
                _ => None,
            })
            .unwrap()
            .expect("compare");
        assert_eq!(done.on.status, TurnStatus::PassiveBypassed);
        assert!(done.total_token_delta_pct.is_none());
        assert!(done.out_token_delta_pct.is_none());
    }

    #[test]
    fn test_empty_cgrm_tag_is_truncated_and_canvas_scalars_returned() {
        // 1. Empty / unclosed <cgrm> tag must surface CompilerTruncated, not PassiveBypassed
        let (base1, _) = spawn_scripted_server(vec![(false, "<cgrm>".into(), 20, 5)]);
        let cfg1 = EndpointConfig { base_url: base1, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out1 = run_turn(&cfg1, &[], "Calculate 2+2", &orders(), &reg, &cancel, |_| {}).expect("empty tag");
        assert!(matches!(out1.status, TurnStatus::CompilerTruncated(_)));

        // 2. Combined turn must return canvas_scalars so export/reload reproduces exact SHA-256
        let (base2, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"rad","r":"v","o":0.35},{"op":"canvas","code":"c=circle(x,y,0,0,rad); r=c; g=c; b=0.2"}]</cgrm>"#.into(), 40, 30),
            (true, "Done.".into(), 70, 5),
        ]);
        let cfg2 = EndpointConfig { base_url: base2, ..Default::default() };
        let out2 = run_turn(&cfg2, &[], "Compute 0.35 and draw circle", &orders(), &reg, &cancel, |_| {}).expect("scalars");
        assert!((out2.canvas_scalars["rad"] - 0.35).abs() < 1e-12);
    }

    #[test]
    fn test_sanitize_res_tags_and_fallback_bare_json_recovery() {
        assert_eq!(sanitize_visible_reply("\n<res>\nHello\n</res>\n"), "Hello");

        // Bare fenced JSON without <cgrm> tags should still execute deterministically
        let (base, _) = spawn_scripted_server(vec![
            (false, "```json\n[{\"op\":\"eval\",\"code\":\"6 * 7\"}]\n```".into(), 30, 15),
            (true, "<res>The exact verified answer is 42.</res>".into(), 50, 10),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute 6 * 7", &orders(), &reg, &cancel, |_| {}).expect("fallback");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into()]));
        assert_eq!(out.reply, "The exact verified answer is 42.");
        assert_eq!(out.verified_math.unwrap()["value"].as_f64().unwrap(), 42.0);
    }

    #[test]
    fn test_data_turn_draws_a_figure_and_checks_the_reply() {
        let (base, reqs) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"x","r":"v","o":[1,2,3,4],"unit":"s"},{"op":"assert","s":"y","r":"v","o":[2.1,3.9,6.2,7.8],"unit":"m"},{"op":"eval","code":"f = fit_line(x, y)"},{"op":"figure","code":"title(\"Walk\"); plot(x, y, f); show(f_slope)"}]</cgrm>"#.into(), 60, 40),
            (true, "The speed is 1.94 m/s, about 7.2 km/h.".into(), 110, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut live = 0;
        let prompt = "Fit a line and plot it: x = 1, 2, 3, 4 s; y = 2.1, 3.9, 6.2, 7.8 m";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |ev| {
            live += usize::from(matches!(ev, ProgressEvent::LiveFigure(_)));
        })
        .expect("figure turn");
        assert_eq!(live, 1);
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into(), "canvas".into()]));
        let figure = out.figure.expect("figure");
        assert!(figure.svg.starts_with("<svg"));
        assert_eq!(figure.payload.as_array().unwrap().len(), 4);
        let check = out.number_check.expect("check");
        assert_eq!((check.from_engine, check.unmatched), (1, vec!["7.2 km/h".to_string()]));
        assert!(check.assumed.is_empty());
        assert_eq!(out.trace[0].commands.len(), out.trace[0].results.len());

        // The model gets the summary of the figure, not the drawing.
        let sent = reqs.lock().unwrap();
        assert!(sent[0].contains("residuals(f)") && !sent[1].contains("<svg"));
    }

    #[test]
    fn a_backpack_corrects_the_model_and_answers() {
        let (base, reqs) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"entails","premise":["rain -> wet","wet"],"conclusion":"rain"}]</cgrm>"#.into(), 40, 30),
            (false, r#"<cgrm>[{"op":"entails","premises":["rain -> wet","wet"],"conclusion":"rain"}]</cgrm>"#.into(), 90, 30),
            (true, "It doesn't follow: something else can wet the street.".into(), 110, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = "Is this argument valid? If it rains the street is wet. The street is wet. So it rained.";
        let out = run_turn(&cfg, &[], prompt, &orders(), &reg, &cancel, |_| {}).expect("logic turn");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["logic".into()]));
        assert_eq!(out.trace.len(), 2);
        assert_eq!(out.trace[1].results[0]["verdict"], "does_not_follow");
        let sent = reqs.lock().unwrap();
        assert!(!sent[0].contains("CGRM-Canvas") && !sent[0].contains("CODATA"), "only this backpack is offered");
        assert!(sent[1].contains("Unknown field 'premise'") && sent[1].contains("usage"));
        assert!(!sent[2].contains("truth_table"), "the model doesn't get what only the sheet shows");
    }

    #[test]
    fn test_inputs_alone_are_not_a_result() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"}]</cgrm>"#.into(), 50, 30),
            (true, "The distance is 10 m.".into(), 130, 10),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute d = 10 m", &orders(), &reg, &cancel, |_| {}).expect("assert only");
        assert!(out.verified_math.is_none());
        assert_eq!(out.number_check.unwrap().from_question, 1);
    }

    #[test]
    #[ignore]
    fn live_e2e_smoke_test() {
        let base_url = std::env::var("CGRM_LIVE_URL").unwrap_or_else(|_| "http://127.0.0.1:1337/v1".into());
        let model = std::env::var("CGRM_LIVE_MODEL").unwrap_or_else(|_| "qwen3.5-9b-generic-gpu".into());
        let prompt = std::env::var("CGRM_LIVE_PROMPT").unwrap_or_else(|_| {
            "Un péndulo simple tiene longitud L = 145 +/- 0.4 cm bajo gravedad estándar g_0. Calcula su periodo exacto T en segundos SI con incertidumbre RSS y dibuja el péndulo en CGRM canvas con etiquetas.".into()
        });
        let out_png = std::env::var("CGRM_LIVE_PNG").ok();
        let cfg = EndpointConfig { base_url, api_key: String::new(), model: model.clone(), temperature: 0.0 };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let toggles = ModuleToggles::default();
        let out = run_turn(&cfg, &[], &prompt, &toggles, &reg, &cancel, |ev| {
            if let ProgressEvent::ProcessStep(s) = ev {
                println!("  [STEP] {s}");
            }
        }).expect("live run_turn");
        println!("=== MODEL: {model} ===");
        println!("STATUS: {:?}", out.status);
        println!("USAGE: in={} out={} tot={} est={}", out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens, out.usage.estimated);
        println!("TIMING: llm={:.1}ms kernel={:.2}ms canvas={:.1}ms rounds={}", out.llm_ms, out.kernel_ms, out.canvas_ms, out.rounds);
        println!("VERIFIED_MATH: {:?}", out.verified_math);
        println!("CANVAS_CODE: {:?}", out.canvas_code);
        println!("CANVAS_LABELS: {:?}", out.canvas_labels);
        if let (Some(path), Some(ref r)) = (out_png, &out.canvas_render) {
            let png = crate::canvas_dsl::encode_png_rgba(r.width, r.height, &r.rgba).expect("encode png");
            std::fs::write(&path, png).expect("write png");
            println!("SAVED_PNG: {path} ({}x{}, sha256={})", r.width, r.height, &r.sha256[..12]);
        }
        println!("NUMBER_CHECK: {:?}", out.number_check);
        println!("FIGURE: {:?}", out.figure.as_ref().map(|f| &f.payload));
        let (reply, thinking) = (out.reply.clone(), out.thinking.clone());
        let stored = crate::storage::StoredTurn::new(prompt, out);
        println!("COMMANDS: {:?}", crate::sheet::commands_of(&stored));
        println!("THINKING_LEN: {}", thinking.len());
        println!("THINKING_TAIL:\n{}", thinking.chars().rev().take(400).collect::<String>().chars().rev().collect::<String>());
        println!("REPLY_PREVIEW:\n{}", reply.chars().take(600).collect::<String>());
    }
}
