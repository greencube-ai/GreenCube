//! The figures a person typed for a table ("Senda Rioja 12, Mareta Rueda 9"), and whether the table holds them. A small
//! engine wrote "Variable" into the price column of things whose prices stood in the message.

use serde_json::Value;
use std::collections::BTreeSet;

/// How many of the figures typed from the first of the table's rows on stand nowhere in it. None when the message does not
/// give the table's rows: fewer than two of them are named in it, or it has more figures than the table has cells (a text
/// to be summed up).
pub fn missing(message: &str, table: &Value) -> Option<usize> {
    let rows = table["rows"].as_array()?;
    let said = words(message);
    let named: Vec<usize> = rows.iter().filter_map(|row| place_of(&words(&text(row.get(0)?)), &said)).collect();
    if named.len() < 2 {
        return None;
    }
    let typed = figures(&message[*named.iter().min()?..]);
    if typed.len() > rows.len() * table["columns"].as_array()?.len() {
        return None;
    }
    let cells = table["columns"].as_array()?.iter().chain(rows.iter().filter_map(Value::as_array).flatten());
    let held: BTreeSet<String> = cells.flat_map(|cell| { let cell = text(cell); let mut held = figures(&cell); held.extend(figures(&closed_up(&cell))); held }).collect();
    Some(typed.difference(&held).count())
}

/// Whether so many are missing that the table is worth writing again: one may have been worked into another or left out
/// on purpose.
pub fn too_many(missing: usize, table: &Value) -> bool {
    missing >= 2 && missing * 2 >= table["rows"].as_array().map_or(0, Vec::len)
}

/// Whether the message gives a list of prices ("rope 8.20 EUR, tent 95 EUR, stove 31 EUR"): three things, each with its own.
pub fn gives_prices(message: &str) -> bool {
    let things = message.split(['\n', ';']).flat_map(|line| line.split(", "));
    let priced = |thing: &&str| {
        let figures = thing.split_whitespace().filter(|word| word.contains(|c: char| c.is_ascii_digit())).collect::<Vec<_>>();
        thing.split(|c: char| !c.is_alphabetic()).any(|word| word.chars().count() >= 3 && !crate::currency::names_money(word))
            && !figures.is_empty()
            && (crate::currency::names_money(thing) || figures.iter().any(|figure| to_the_cent(figure)))
    };
    things.filter(priced).nth(2).is_some()
}

/// "68.40" and "68,40".
fn to_the_cent(figure: &str) -> bool {
    let figure = figure.trim_matches(|c: char| !c.is_ascii_digit());
    figure.rsplit_once(['.', ',']).is_some_and(|(whole, cents)| {
        cents.len() == 2 && [whole, cents].iter().all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
    })
}

/// Parse one numeric price token ("64", "7.80", "7,80", "€15", "$12.50") -> (value, has_decimals).
fn parse_price_token(token: &str) -> Option<(f64, bool)> {
    let trimmed = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != ',');
    if trimmed.is_empty() || !trimmed.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') {
        return None;
    }
    let has_dot = trimmed.contains('.');
    let has_comma = trimmed.contains(',');
    let (normalized, has_dec) = match (has_dot, has_comma) {
        (false, false) => (trimmed.to_string(), false),
        (true, false) | (false, true) => {
            let mark = if has_comma { ',' } else { '.' };
            let parts: Vec<&str> = trimmed.split(mark).collect();
            if parts.len() == 2 && !parts[0].is_empty() && (parts[1].len() == 1 || parts[1].len() == 2) {
                (format!("{}.{}", parts[0], parts[1]), true)
            } else {
                // Thousands separator like 1,000 or invalid multiple marks
                return None;
            }
        }
        (true, true) => return None,
    };
    let val: f64 = normalized.parse().ok()?;
    (val.is_finite() && val >= 0.0).then_some((val, has_dec))
}

/// Parse a plain item-price list ("oak planks 64, brass hinges 7.80, varnish 18.40") into `(label, amount)` pairs.
/// Returns empty if multiplication/rate phrasing is present or if any item carries multiple numbers (e.g. "2 planks 32").
fn parse_plain_price_list(message: &str) -> (Vec<(String, f64)>, bool) {
    let padded = format!(" {} ", crate::routing::normalize(message));
    const RATE_OR_MUL: &[&str] = &[
        " x ", " each ", " per ", " cada ", " por ", " times ", " veces ", " monthly ", " al mes ", " a month ",
    ];
    if message.contains('*') || RATE_OR_MUL.iter().any(|w| padded.contains(w)) {
        return (Vec::new(), false);
    }
    let mut items = Vec::new();
    let mut any_dec = false;
    for raw_line in message.split(['\n', ';']) {
        let mut line = raw_line.trim();
        if let Some((_, after)) = line.split_once(':') {
            if !after.trim().is_empty() && after.chars().any(|c| c.is_ascii_digit()) {
                line = after.trim();
            }
        }
        for chunk in line.split(", ") {
            // Split final conjunction ("paint 12 and brushes 5" / "pintura 12 y brochas 5")
            let sub_parts: Vec<&str> = chunk
                .split(" and ")
                .flat_map(|s| s.split(" y "))
                .flat_map(|s| s.split(" i "))
                .collect();
            for part in sub_parts {
                let tokens: Vec<&str> = part.split_whitespace().collect();
                let mut nums = Vec::new();
                let mut label_words = Vec::new();
                for tok in tokens {
                    if tok.chars().any(|c| c.is_ascii_digit()) {
                        if let Some((v, dec)) = parse_price_token(tok) {
                            nums.push((v, dec));
                        } else {
                            // Unparseable numeric token (e.g. "2x", "100ml") -> skip this chunk cleanly
                            nums.clear();
                            label_words.clear();
                            break;
                        }
                    } else {
                        let clean = tok.trim_matches(|c: char| !c.is_alphabetic());
                        if clean.chars().count() >= 2 && !crate::currency::names_money(clean) {
                            label_words.push(clean);
                        }
                    }
                }
                if nums.len() == 1 && !label_words.is_empty() {
                    let (v, dec) = nums[0];
                    any_dec |= dec;
                    items.push((label_words.join(" "), v));
                }
            }
        }
    }
    (items, any_dec)
}

fn fmt_amount(val: f64, decimals: bool) -> String {
    if decimals || (val - val.round()).abs() > 0.005 {
        format!("{val:.2}")
    } else {
        format!("{:.0}", val.round())
    }
}

/// Exact arithmetic hint for a plain typed item-price list (or a short "without X?" follow-up),
/// so small local models add items up instead of multiplying or mis-subtracting.
pub fn price_list_math_note(prompt: &str, prior_user_newest_first: &[&str]) -> Option<String> {
    let plain = format!(" {} ", crate::routing::normalize(prompt));
    let (items, any_dec) = parse_plain_price_list(prompt);
    let asks_sum = gives_prices(prompt)
        || [
            " sum ", " add ", " total ", " cost ", " costs ", " suma ", " cuanto ", " quant ",
            " how much ", " spend ", " gasto ", " budget ", " presupuesto ", " pressupost ",
            " table ", " tabla ", " taula ",
        ]
        .iter()
        .any(|cue| plain.contains(cue));
    if items.len() >= 2 && asks_sum {
        let total: f64 = items.iter().map(|(_, v)| *v).sum();
        let terms: Vec<String> = items.iter().map(|(_, v)| fmt_amount(*v, any_dec && (v - v.round()).abs() > 0.005)).collect();
        return Some(format!(
            "\n- Exact arithmetic for the user's list (use this exact total, add all items, do not multiply): {} = {}.",
            terms.join(" + "),
            fmt_amount(total, any_dec)
        ));
    }

    // Short exclusion follow-up ("and without the hinges?", "y sin la pintura?") after a recent price list.
    const EXCLUDE: &[&str] = &[
        " without ", " sin ", " sense ", " minus ", " menos ", " menys ",
        " drop ", " remove ", " quita ", " quitando ", " treu ", " except ", " excepto ", " llevat ",
    ];
    if prompt.split_whitespace().count() <= 16 && EXCLUDE.iter().any(|cue| plain.contains(cue)) {
        let prompt_words: Vec<String> = plain
            .split_whitespace()
            .filter(|w| w.chars().count() >= 3)
            .map(|w| w.strip_suffix("es").or_else(|| w.strip_suffix('s')).unwrap_or(w).to_string())
            .collect();
        for prev in prior_user_newest_first {
            let (prev_items, prev_dec) = parse_plain_price_list(prev);
            if prev_items.len() < 2 {
                continue;
            }
            let excluded: Vec<&(String, f64)> = prev_items
                .iter()
                .filter(|(label, _)| {
                    crate::routing::normalize(label)
                        .split_whitespace()
                        .filter(|w| w.chars().count() >= 3)
                        .map(|w| w.strip_suffix("es").or_else(|| w.strip_suffix('s')).unwrap_or(w).to_string())
                        .any(|stem| prompt_words.contains(&stem))
                })
                .collect();
            if !excluded.is_empty() && excluded.len() < prev_items.len() {
                let total: f64 = prev_items.iter().map(|(_, v)| *v).sum();
                let excl_sum: f64 = excluded.iter().map(|(_, v)| *v).sum();
                let remaining = total - excl_sum;
                let names: Vec<&str> = excluded.iter().map(|(n, _)| n.as_str()).collect();
                return Some(format!(
                    "\n- Exact arithmetic for the user's list without {} ({}): {} - {} = {}. Use this exact figure.",
                    names.join(", "),
                    fmt_amount(excl_sum, prev_dec),
                    fmt_amount(total, prev_dec),
                    fmt_amount(excl_sum, prev_dec),
                    fmt_amount(remaining, prev_dec),
                ));
            }
        }
    }
    None
}

fn text(cell: &Value) -> String {
    cell.as_str().map_or_else(|| cell.to_string(), str::to_string)
}

/// The words of a text, plain, each with where it begins.
fn words(text: &str) -> Vec<(usize, String)> {
    let mut words = Vec::new();
    let mut start = None;
    for (at, c) in text.char_indices().chain([(text.len(), ' ')]) {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(at),
            (false, Some(from)) => {
                words.push((from, crate::routing::normalize(&text[from..at]).trim().to_string()));
                start = None;
            }
            _ => {}
        }
    }
    words
}

/// Where a row's name stands in the message: its first two words side by side, or its only one.
fn place_of(name: &[(usize, String)], said: &[(usize, String)]) -> Option<usize> {
    let begins = &name[..name.len().min(2)];
    if !begins.iter().any(|(_, word)| word.chars().any(char::is_alphabetic)) {
        return None;
    }
    said.windows(begins.len()).find(|here| here.iter().zip(begins).all(|(a, b)| a.1 == b.1)).map(|here| here[0].0)
}

/// The figures of a text, each written one way: "4,80", "4.80" and "4.8" are the same, and so are "1.000" and "1000".
fn figures(text: &str) -> BTreeSet<String> {
    let mark = |c: char| c == '.' || c == ',';
    text.split(|c: char| !c.is_ascii_digit() && !mark(c))
        .map(|figure| figure.trim_matches(mark))
        .filter(|figure| !figure.is_empty())
        .map(|figure| {
            let digits = |part: &str| part.replace(mark, "");
            match figure.rfind(mark) {
                // Three digits after the mark are thousands.
                Some(at) if figure.len() - at != 4 => {
                    let after = figure[at + 1..].trim_end_matches('0');
                    if after.is_empty() { digits(&figure[..at]) } else { format!("{}.{after}", digits(&figure[..at])) }
                }
                _ => digits(figure),
            }
        })
        .collect()
}

/// A cell with the spaces inside its figures taken out ("1 000").
fn closed_up(cell: &str) -> String {
    let chars: Vec<char> = cell.chars().collect();
    let digit = |at: Option<usize>| at.and_then(|at| chars.get(at)).is_some_and(char::is_ascii_digit);
    chars.iter().enumerate().filter(|(at, c)| !(c.is_whitespace() && digit(at.checked_sub(1)) && digit(Some(at + 1)))).map(|(_, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lost(message: &str, columns: Value, rows: Value) -> Option<usize> {
        let table = json!({ "type": "table", "columns": columns, "rows": rows });
        missing(message, &table).filter(|missing| too_many(*missing, &table))
    }

    #[test]
    fn typed_figures_left_out_are_counted() {
        let ask = "a table of 3 lamps with room and watts: Arc lamp hall 40, Globe attic 25, Reed lamp porch 15";
        let columns = json!(["Lamp", "Room", "Watts"]);
        assert_eq!(lost(ask, columns.clone(), json!([["Arc lamp", "Hall", "varies"], ["Globe", "Attic", "varies"], ["Reed lamp", "Porch", "varies"]])), Some(3));
        // One of them taken into the name.
        assert_eq!(lost(ask, columns.clone(), json!([["Arc lamp hall 40", "Hall", "?"], ["Globe", "Attic", "?"], ["Reed lamp", "Porch", "?"]])), Some(2));
        assert_eq!(lost(ask, columns, json!([["Arc lamp", "Hall", "40 W"], ["Globe", "Attic", 25], ["Reed lamp", "Porch", "15"]])), None);
    }

    #[test]
    fn a_list_of_prices_is_told_from_a_question_about_them() {
        assert!(gives_prices("table of my gear: rope 8.20 EUR, tent 95 EUR, stove 31 EUR"));
        assert!(gives_prices("corda 8,20\nllanterna 12,50\nfogonet 31,00"));
        assert!(gives_prices("cuerda 8 €, tienda 95 € y mochila, hornillo 31 €"));
        assert!(!gives_prices("what do a rope, a tent and a stove cost in euros"));
        assert!(!gives_prices("price in euros of the model 16, the model 17, the model 18"));
        assert!(!gives_prices("a flight for less than 90 euros"));
    }

    #[test]
    fn a_figure_is_the_same_however_it_is_written() {
        let ask = "Tabelle: Säge 1000 g 4.80, Hobel 2.500 g 12,5, Zange 300 g 7";
        assert_eq!(lost(ask, json!(["Was", "Gewicht", "Preis"]), json!([["Säge", "1.000 g", "4,80 €"], ["Hobel", "2 500 g", "12,50 €"], ["Zange", "300 g", "7,00 €"]])), None);
    }

    #[test]
    fn a_message_that_does_not_give_the_rows_asks_for_nothing() {
        // What is asked about, not what goes in.
        assert_eq!(lost("a table of 4 lakes over 1000 km2 in 2024, 3 columns", json!(["Lake", "Area"]), json!([["Ladoga", "17,700"], ["Onega", "9,700"]])), None);
        // Figures before the first name are how many, not data.
        assert_eq!(lost("the 2 best of 10 for 2 people: Oslo or Turin", json!(["City", "Why"]), json!([["Oslo", "sea"], ["Turin", "food"]])), None);
        // A long text with more figures than the table has room for.
        let long = "Oslo 1 2 3 4 5 6 7 8 9, Turin 10 11 12";
        assert_eq!(lost(long, json!(["City", "Why"]), json!([["Oslo", "sea"], ["Turin", "food"]])), None);
        assert_eq!(lost("", json!(["A"]), json!([])), None);
    }

    #[test]
    fn plain_price_lists_and_without_followups_are_computed_exactly() {
        let list = "total cost: boards 64, latches 7.80, varnish 18.40, rollers 8";
        let note = price_list_math_note(list, &[]).expect("plain list should produce exact sum");
        assert!(note.contains("= 98.20"), "{note}");
        let followup = price_list_math_note("and without the latches?", &[list]).expect("exclusion follow-up should subtract");
        assert!(followup.contains("98.20 - 7.80 = 90.40"), "{followup}");
        // Multiplication / unit-rate lists must not be wrongly summed.
        assert!(price_list_math_note("total: 3 x 12 boards, 4 x 5 screws", &[]).is_none());
        assert!(price_list_math_note("4 packs at 5 each, 2 rolls at 8 each", &[]).is_none());
    }
}
