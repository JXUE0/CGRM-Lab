//! CGRM-Audio as a backpack: sounds from notes or from a formula of time, and what can be measured in them.

use cgrm_audio::{render_audio, render_audio_viz_png, AudioSpec};
use serde_json::{json, Map, Value};

use crate::backpack::{four, Answer, Backpack, Field, Refusal, Tone, Values, View, Warning};
use crate::media::{file_name, keep, Kind};

const WORDS: &[&str] = &[
    "sound", "sonido", "audio", "melody", "melodía", "melodia", "chord", "acorde", "listen", "escuchar", "doppler",
    "beat frequency", "beats per second", "batido", "pulsaciones", "synth", "sintetiza", "musical", "música", "musica",
    "overtone", "armónico", "armonico", "tuning fork", "diapasón", "diapason", " tone ", " tono ", "440 hz", ".wav",
];

const GUIDE: &str = r#"Makes a sound and measures it. One command, with one of these forms:
- a formula of t in seconds, for left l and right r: {"op":"audio","title":"Two forks","duration_s":4,"math_code":"s = 0.4*sin(tau*440*t) + 0.4*sin(tau*444*t); l = s; r = s"}
- notes as NOTE:BEATS@VOLUME, chords with commas and ~ for a rest: {"op":"audio","title":"Arpeggio","bpm":96,"engine":"karplus","pattern":"A3:1 C4:1 [A3,C4,E4]:2@0.7 ~:1"}
- several at once: "tracks":[{"name":"bass","engine":"fm","pattern":"A2:4"},{"name":"wind","math_code":"s = 0.2*noise(300*t,0); l = s; r = s"}]
engine: karplus (plucked string), fm (bell, piano), subtractive (strings, bass), percussion (kick snare hihat clap timpani).
Keep the sum below 1, or it is cut. Give duration_s with a formula."#;

const DOPPLER: &str = "\nA source of frequency f0 that passes at speed v and distance d, with c = 343: ts = t - t_pass; te = (c*c*ts - sqrt(c*c*v*v*ts*ts + (c*c - v*v)*d*d))/(c*c - v*v); phase = tau*f0*te. Never multiply a changing frequency by t.";

const USAGE: &str = r#"{"op":"audio","duration_s":2,"math_code":"s = 0.5*sin(tau*440*t); l = s; r = s"} or {"op":"audio","bpm":96,"engine":"karplus","pattern":"A3:1 E4:1"}"#;

pub struct AudioPack;

impl Backpack for AudioPack {
    fn id(&self) -> &'static str {
        "audio"
    }

    fn name(&self) -> &'static str {
        "CGRM-Audio"
    }

    fn ops(&self) -> &'static [&'static str] {
        &["audio"]
    }

    fn matches(&self, prompt: &str) -> bool {
        // The speed of sound is a number for a calculation, and nobody wants to hear it.
        let low = prompt.to_lowercase().replace("speed of sound", "").replace("velocidad del sonido", "");
        WORDS.iter().any(|w| low.contains(w))
    }

    fn guide(&self, prompt: &str) -> String {
        let low = prompt.to_lowercase();
        let passes = ["doppler", "siren", "sirena"].iter().any(|w| low.contains(w));
        format!("{GUIDE}{}", if passes { DOPPLER } else { "" })
    }

    fn run(&self, command: &Value) -> Result<Answer, Refusal> {
        let refuse = |error: String| Refusal { error, usage: Some(USAGE) };
        let spec = request(command).map_err(refuse)?;
        let sound = render_audio(&spec).map_err(refuse)?;
        let d = &sound.diagnostics;
        let sheet = render_audio_viz_png(&sound.left, &sound.right, sound.sample_rate, d).map_err(refuse)?;

        let mut warnings = Vec::new();
        let mut warn = |key, text: String| warnings.push(Warning { key, text });
        if d.silence_pct > 95.0 {
            warn("sound_silent", "Almost nothing sounds.".into());
        }
        if d.clipped_samples > 0 {
            warn("sound_cut", format!("{} samples were too loud and were cut, so this is not exactly the sound of the formula. Lower the volume.", d.clipped_samples));
        }
        if d.dc_offset_warning {
            warn("sound_offset", "The wave is not centered on zero. Multiply by the pan instead of adding it.".into());
        }

        let mut result = json!({
            "ok": true,
            "kind": "audio",
            "verdict": "sound",
            "duration": {"value": d.duration_s, "unit": "s"},
            "peak_dbfs": d.peak_db,
            "warnings": warnings.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
        });
        let mut items = vec![("duration".to_string(), format!("{} s", d.duration_s))];
        if d.dominant_freq_hz > 1.0 {
            result["strongest_frequency"] = json!({"value": d.dominant_freq_hz, "unit": "Hz"});
            items.push(("strongest_frequency".into(), format!("{} Hz", d.dominant_freq_hz)));
            let others: Vec<f64> = d.top_peaks_hz.iter().copied().filter(|f| (f - d.dominant_freq_hz).abs() > 0.5).take(4).collect();
            if !others.is_empty() {
                items.push(("other_frequencies".into(), others.iter().map(|f| format!("{f} Hz")).collect::<Vec<_>>().join(", ")));
                result["other_frequencies"] = json!({"value": others, "unit": "Hz"});
            }
            if let Some(wave) = d.sci_handoff.get("wavelength_air_20c") {
                result["wavelength_in_air"] = json!({"value": wave.value, "unit": wave.unit});
                items.push(("wavelength_in_air".into(), format!("{} {}", wave.value, wave.unit)));
            }
        }
        items.push(("peak".into(), format!("{} dBFS", d.peak_db)));

        let says = "The sound was made, and these numbers were measured in it.";
        let media = vec![
            keep(Kind::Sound, "sound", file_name(&spec.title, "wav"), sound.wav_bytes),
            keep(Kind::Picture, "wave", file_name(&spec.title, "png"), sheet),
        ];
        let view = View {
            pack: "audio",
            verdict: "sound",
            says,
            detail: None,
            tone: if warnings.is_empty() { Tone::Holds } else { Tone::Unknown },
            main: (d.dominant_freq_hz > 1.0).then(|| ("strongest_frequency", four(d.dominant_freq_hz).to_string(), "Hz")),
            fields: fields_of(command),
            values: vec![Values { label: "measured", items }],
            steps: Vec::new(),
            table: None,
            warnings,
            media,
            sha256: sound.diagnostics.sha256.clone(),
        };
        Ok(Answer { result, view })
    }
}

/// The keys of a track that a command with a single one can have at its top.
const OF_TRACK: &[&str] = &["name", "synth", "engine", "pattern", "math_code", "start_beat", "repeat", "gain", "pan"];

fn request(command: &Value) -> Result<AudioSpec, String> {
    let mut spec = command.as_object().ok_or("The command is not an object.")?.clone();
    spec.remove("op");
    if !spec.contains_key("tracks") {
        let mut only = Map::new();
        for key in OF_TRACK {
            if let Some(v) = spec.remove(*key) {
                only.insert(key.to_string(), v);
            }
        }
        if !only.contains_key("pattern") && !only.contains_key("math_code") && !only.contains_key("synth") {
            return Err("A sound needs 'math_code', 'pattern' or 'tracks'.".into());
        }
        spec.insert("tracks".into(), json!([only]));
    }
    for track in spec.get_mut("tracks").and_then(Value::as_array_mut).ok_or("'tracks' has to be a list.")? {
        long_form(track.as_object_mut().ok_or("Each track has to be an object.")?);
    }
    serde_json::from_value(Value::Object(spec)).map_err(|e| e.to_string())
}

/// Puts the engine inside `synth` and the formula outside it, which is where models get them wrong.
fn long_form(track: &mut Map<String, Value>) {
    let engine = track.remove("engine");
    let mut synth = match track.remove("synth") {
        Some(Value::Object(o)) => o,
        Some(Value::String(name)) => Map::from_iter([("engine".to_string(), json!(name))]),
        _ => Map::new(),
    };
    if let Some(code) = synth.remove("math_code") {
        track.entry("math_code").or_insert(code);
    }
    if let Some(engine) = engine {
        synth.entry("engine").or_insert(engine);
    }
    if !synth.contains_key("engine") {
        synth.insert("engine".into(), json!(if track.contains_key("math_code") { "math" } else { "subtractive" }));
    }
    track.insert("synth".into(), Value::Object(synth));
}

fn fields_of(command: &Value) -> Vec<Field> {
    let mut out = Vec::new();
    let mut add = |path: String, label, of: &str| match command.pointer(&path) {
        Some(Value::String(text)) => out.push(Field { path, label, of: of.into(), value: text.clone(), number: false, tone: None }),
        Some(Value::Number(n)) => out.push(Field { path, label, of: of.into(), value: n.to_string(), number: true, tone: None }),
        _ => {}
    };
    let mut track = |at: &str, of: &str| {
        add(format!("{at}/math_code"), "sound_formula", of);
        add(format!("{at}/synth/math_code"), "sound_formula", of);
        add(format!("{at}/pattern"), "notes", of);
    };
    match command["tracks"].as_array() {
        Some(tracks) => {
            for (i, t) in tracks.iter().enumerate() {
                track(&format!("/tracks/{i}"), t["name"].as_str().unwrap_or(&(i + 1).to_string()));
            }
        }
        None => track("", ""),
    }
    add("/bpm".into(), "bpm", "");
    add("/duration_s".into(), "duration", "");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(command: Value) -> Answer {
        AudioPack.run(&command).unwrap_or_else(|r| panic!("{}", r.error))
    }

    #[test]
    fn a_tone_is_measured_and_not_guessed() {
        let a = run(json!({"op": "audio", "duration_s": 1, "math_code": "s = 0.5*sin(tau*440*t); l = s; r = s"}));
        let f = a.result["strongest_frequency"]["value"].as_f64().unwrap();
        assert!((f - 440.0).abs() < 2.0, "{f}");
        assert_eq!(a.view.tone, Tone::Holds);
        assert_eq!(a.view.media.len(), 2);
        assert_eq!(a.view.fields.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["/math_code", "/duration_s"]);
        assert!(!a.result.to_string().contains("sha256"), "the model gets no hashes");
    }

    #[test]
    fn the_formula_can_be_inside_the_synth() {
        let a = run(json!({"op": "audio", "duration_s": 1, "tracks": [{"synth": {"engine": "math", "math_code": "l = 0.3*sin(tau*220*t); r = l"}}]}));
        assert_eq!(a.view.fields[0].path, "/tracks/0/synth/math_code");
    }

    #[test]
    fn notes_play_and_a_loud_sound_is_told() {
        assert_eq!(run(json!({"op": "audio", "engine": "karplus", "pattern": "A3:1 E4:1"})).view.fields[0].label, "notes");
        let loud = run(json!({"op": "audio", "duration_s": 1, "math_code": "s = 3*sin(tau*440*t); l = s; r = s"}));
        assert_eq!(loud.view.warnings[0].key, "sound_cut");
        assert_eq!(loud.view.tone, Tone::Unknown);
    }

    #[test]
    fn only_a_question_about_sounds_needs_it() {
        assert!(AudioPack.matches("Let me hear the sound of two forks") && AudioPack.matches("Haz un sonido de 440 Hz"));
        assert!(!AudioPack.matches("What is the speed of sound at 20 degC?"));
        assert!(AudioPack.guide("an ambulance and its Doppler effect").contains("t_pass") && !AudioPack.guide("a chord").contains("t_pass"));
    }

    #[test]
    fn a_mistake_comes_back_with_the_right_form() {
        for wrong in [json!({"op": "audio"}), json!({"op": "audio", "math_code": "l = q", "duration_s": 1}), json!({"op": "audio", "patern": "A3:1"})] {
            let refusal = AudioPack.run(&wrong).unwrap_err();
            assert!(refusal.usage.is_some() && !refusal.error.is_empty());
        }
    }
}
