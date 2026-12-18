//! Dimensional unit parsing and exact canonical normalization across
//! time, bytes (SI & IEC binary), length, mass, temperature, currency,
//! percentages/percentage-points, ratios, concentration, molecular mass, frequency, and rates.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurrencyCode {
    Usd,
    Eur,
    Gbp,
    Inr,
    Jpy,
    Chf,
    Cad,
    Aud,
}

impl CurrencyCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Usd => "USD",
            Self::Eur => "EUR",
            Self::Gbp => "GBP",
            Self::Inr => "INR",
            Self::Jpy => "JPY",
            Self::Chf => "CHF",
            Self::Cad => "CAD",
            Self::Aud => "AUD",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dimension {
    Time,
    Bytes,
    Length,
    Mass,
    Temperature,
    Currency(CurrencyCode),
    Percent,
    PercentagePoints,
    Ratio,
    Concentration,
    MolecularMass,
    Frequency,
    DataRate,
    Dimensionless,
}

impl Dimension {
    pub fn label(self) -> String {
        match self {
            Self::Time => "time".to_string(),
            Self::Bytes => "bytes".to_string(),
            Self::Length => "length".to_string(),
            Self::Mass => "mass".to_string(),
            Self::Temperature => "temperature".to_string(),
            Self::Currency(c) => format!("currency({})", c.as_str()),
            Self::Percent => "percent".to_string(),
            Self::PercentagePoints => "percentage_points".to_string(),
            Self::Ratio => "ratio".to_string(),
            Self::Concentration => "concentration".to_string(),
            Self::MolecularMass => "molecular_mass".to_string(),
            Self::Frequency => "frequency".to_string(),
            Self::DataRate => "data_rate".to_string(),
            Self::Dimensionless => "dimensionless".to_string(),
        }
    }

    pub fn is_currency(self) -> bool {
        matches!(self, Self::Currency(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempUnit {
    Celsius,
    Fahrenheit,
    Kelvin,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnitSpec {
    pub raw: String,
    pub dimension: Dimension,
    /// Multiplicative factor to base unit (ignored for affine Temperature conversions).
    pub factor: f64,
    pub temp_unit: Option<TempUnit>,
    /// Distinguishes IEC binary (`KiB`/`MiB`/`GiB`/`TiB`) from SI decimal (`KB`/`MB`/`GB`/`TB`).
    pub is_binary_iec: bool,
}

impl UnitSpec {
    fn linear(raw: &str, dimension: Dimension, factor: f64) -> Self {
        Self {
            raw: raw.to_string(),
            dimension,
            factor,
            temp_unit: None,
            is_binary_iec: false,
        }
    }

    fn bytes(raw: &str, factor: f64, is_binary_iec: bool) -> Self {
        Self {
            raw: raw.to_string(),
            dimension: Dimension::Bytes,
            factor,
            temp_unit: None,
            is_binary_iec,
        }
    }

    fn temp(raw: &str, temp_unit: TempUnit) -> Self {
        Self {
            raw: raw.to_string(),
            dimension: Dimension::Temperature,
            factor: 1.0,
            temp_unit: Some(temp_unit),
            is_binary_iec: false,
        }
    }

    /// Convert `value` in this unit into the canonical base unit of its dimension.
    pub fn to_canonical(&self, value: f64) -> f64 {
        match self.temp_unit {
            Some(TempUnit::Celsius) => value + 273.15,
            Some(TempUnit::Fahrenheit) => (value - 32.0) * (5.0 / 9.0) + 273.15,
            Some(TempUnit::Kelvin) => value,
            None => value * self.factor,
        }
    }
}

/// Parse a leading currency prefix such as `$`, `€`, `£`, `₹`, `¥`, `USD`, `EUR`, `GBP`, `INR`.
pub fn parse_currency_prefix(token: &str) -> Option<UnitSpec> {
    let trimmed = token.trim();
    match trimmed {
        "$" | "US$" | "USD" | "usd" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Usd),
            1.0,
        )),
        "€" | "EUR" | "eur" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Eur),
            1.0,
        )),
        "£" | "GBP" | "gbp" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Gbp),
            1.0,
        )),
        "₹" | "INR" | "inr" | "Rs" | "Rs." | "INR." => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Inr),
            1.0,
        )),
        "¥" | "JPY" | "jpy" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Jpy),
            1.0,
        )),
        "CHF" | "chf" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Chf),
            1.0,
        )),
        "CAD" | "CA$" | "cad" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Cad),
            1.0,
        )),
        "AUD" | "A$" | "aud" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Aud),
            1.0,
        )),
        _ => None,
    }
}

/// Parse a unit token (or two-word phrase like `"percentage points"`) following a number.
pub fn parse_unit_token(raw: &str) -> Option<UnitSpec> {
    let trimmed = raw.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | ']' | '.'));
    if trimmed.is_empty() {
        return None;
    }

    // Exact case-sensitive checks first for disambiguating units like `mM` vs `mm`, `B` vs `b`, `K` vs `k`, `MiB` vs `MB`
    match trimmed {
        // Binary IEC bytes
        "KiB" | "kibibyte" | "kibibytes" => return Some(UnitSpec::bytes(trimmed, 1024.0, true)),
        "MiB" | "mebibyte" | "mebibytes" => {
            return Some(UnitSpec::bytes(trimmed, 1_048_576.0, true))
        }
        "GiB" | "gibibyte" | "gibibytes" => {
            return Some(UnitSpec::bytes(trimmed, 1_073_741_824.0, true))
        }
        "TiB" | "tebibyte" | "tebibytes" => {
            return Some(UnitSpec::bytes(trimmed, 1_099_511_627_776.0, true))
        }
        // SI decimal bytes
        "B" => return Some(UnitSpec::bytes(trimmed, 1.0, false)),
        "KB" | "kB" => return Some(UnitSpec::bytes(trimmed, 1_000.0, false)),
        "MB" => return Some(UnitSpec::bytes(trimmed, 1_000_000.0, false)),
        "GB" => return Some(UnitSpec::bytes(trimmed, 1_000_000_000.0, false)),
        "TB" => return Some(UnitSpec::bytes(trimmed, 1_000_000_000_000.0, false)),
        // Concentrations (biomedical SciFact)
        "pM" => return Some(UnitSpec::linear(trimmed, Dimension::Concentration, 1e-12)),
        "nM" => return Some(UnitSpec::linear(trimmed, Dimension::Concentration, 1e-9)),
        "uM" | "µM" | "μM" => {
            return Some(UnitSpec::linear(trimmed, Dimension::Concentration, 1e-6))
        }
        "mM" => return Some(UnitSpec::linear(trimmed, Dimension::Concentration, 1e-3)),
        // Molecular mass
        "Da" => return Some(UnitSpec::linear(trimmed, Dimension::MolecularMass, 1.0)),
        "kDa" => return Some(UnitSpec::linear(trimmed, Dimension::MolecularMass, 1e3)),
        "MDa" => return Some(UnitSpec::linear(trimmed, Dimension::MolecularMass, 1e6)),
        // Temperature symbols
        "°C" | "℃" => return Some(UnitSpec::temp(trimmed, TempUnit::Celsius)),
        "°F" | "℉" => return Some(UnitSpec::temp(trimmed, TempUnit::Fahrenheit)),
        "K" => return Some(UnitSpec::temp(trimmed, TempUnit::Kelvin)),
        _ => {}
    }

    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        // Time (base: seconds)
        "ns" | "nanosecond" | "nanoseconds" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 1e-9))
        }
        "us" | "µs" | "μs" | "microsecond" | "microseconds" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 1e-6))
        }
        "ms" | "msec" | "millisecond" | "milliseconds" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 1e-3))
        }
        "s" | "sec" | "secs" | "second" | "seconds" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 1.0))
        }
        "min" | "mins" | "minute" | "minutes" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 60.0))
        }
        "h" | "hr" | "hrs" | "hour" | "hours" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 3600.0))
        }
        "day" | "days" => Some(UnitSpec::linear(trimmed, Dimension::Time, 86_400.0)),
        "week" | "weeks" | "wk" | "wks" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 604_800.0))
        }
        "month" | "months" => Some(UnitSpec::linear(trimmed, Dimension::Time, 2_629_800.0)),
        "year" | "years" | "yr" | "yrs" => {
            Some(UnitSpec::linear(trimmed, Dimension::Time, 31_557_600.0))
        }

        // Bytes word forms & case-insensitive IEC
        "byte" | "bytes" => Some(UnitSpec::bytes(trimmed, 1.0, false)),
        "kilobyte" | "kilobytes" | "kb" => Some(UnitSpec::bytes(trimmed, 1_000.0, false)),
        "megabyte" | "megabytes" | "mb" => Some(UnitSpec::bytes(trimmed, 1_000_000.0, false)),
        "gigabyte" | "gigabytes" | "gb" => Some(UnitSpec::bytes(trimmed, 1_000_000_000.0, false)),
        "terabyte" | "terabytes" | "tb" => {
            Some(UnitSpec::bytes(trimmed, 1_000_000_000_000.0, false))
        }
        "kib" => Some(UnitSpec::bytes(trimmed, 1024.0, true)),
        "mib" => Some(UnitSpec::bytes(trimmed, 1_048_576.0, true)),
        "gib" => Some(UnitSpec::bytes(trimmed, 1_073_741_824.0, true)),
        "tib" => Some(UnitSpec::bytes(trimmed, 1_099_511_627_776.0, true)),

        // Length (base: meters)
        "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1e-9))
        }
        "um" | "µm" | "μm" | "micrometer" | "micrometers" | "micron" | "microns" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1e-6))
        }
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1e-3))
        }
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1e-2))
        }
        "m" | "meter" | "meters" | "metre" | "metres" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1.0))
        }
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => {
            Some(UnitSpec::linear(trimmed, Dimension::Length, 1e3))
        }
        "inch" | "inches" => Some(UnitSpec::linear(trimmed, Dimension::Length, 0.0254)),
        "ft" | "foot" | "feet" => Some(UnitSpec::linear(trimmed, Dimension::Length, 0.3048)),
        "mi" | "mile" | "miles" => Some(UnitSpec::linear(trimmed, Dimension::Length, 1609.344)),

        // Mass (base: grams)
        "ng" | "nanogram" | "nanograms" => Some(UnitSpec::linear(trimmed, Dimension::Mass, 1e-9)),
        "ug" | "µg" | "μg" | "mcg" | "microgram" | "micrograms" => {
            Some(UnitSpec::linear(trimmed, Dimension::Mass, 1e-6))
        }
        "mg" | "milligram" | "milligrams" => Some(UnitSpec::linear(trimmed, Dimension::Mass, 1e-3)),
        "g" | "gram" | "grams" => Some(UnitSpec::linear(trimmed, Dimension::Mass, 1.0)),
        "kg" | "kilogram" | "kilograms" => Some(UnitSpec::linear(trimmed, Dimension::Mass, 1e3)),
        "lb" | "lbs" | "pound" | "pounds" => {
            Some(UnitSpec::linear(trimmed, Dimension::Mass, 453.59237))
        }
        "oz" | "ounce" | "ounces" => Some(UnitSpec::linear(trimmed, Dimension::Mass, 28.349523)),
        "ton" | "tons" | "tonne" | "tonnes" => {
            Some(UnitSpec::linear(trimmed, Dimension::Mass, 1e6))
        }

        // Temperature words
        "celsius" | "centigrade" | "c" => Some(UnitSpec::temp(trimmed, TempUnit::Celsius)),
        "fahrenheit" | "f" => Some(UnitSpec::temp(trimmed, TempUnit::Fahrenheit)),
        "kelvin" => Some(UnitSpec::temp(trimmed, TempUnit::Kelvin)),

        // Currencies (trailing)
        "usd" | "dollar" | "dollars" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Usd),
            1.0,
        )),
        "eur" | "euro" | "euros" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Eur),
            1.0,
        )),
        "gbp" | "sterling" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Gbp),
            1.0,
        )),
        "inr" | "rupee" | "rupees" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Inr),
            1.0,
        )),
        "jpy" | "yen" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Jpy),
            1.0,
        )),
        "chf" | "franc" | "francs" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Chf),
            1.0,
        )),
        "cad" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Cad),
            1.0,
        )),
        "aud" => Some(UnitSpec::linear(
            trimmed,
            Dimension::Currency(CurrencyCode::Aud),
            1.0,
        )),

        // Percentages vs Percentage Points
        "%" | "percent" | "percentage" | "pct" => {
            Some(UnitSpec::linear(trimmed, Dimension::Percent, 1.0))
        }
        "pp" | "bps" | "percentage point" | "percentage points" => {
            let factor = if lower == "bps" { 0.01 } else { 1.0 };
            Some(UnitSpec::linear(
                trimmed,
                Dimension::PercentagePoints,
                factor,
            ))
        }

        // Multipliers / ratios
        "x" | "×" | "fold" | "-fold" | "times" => {
            Some(UnitSpec::linear(trimmed, Dimension::Ratio, 1.0))
        }

        // Frequency
        "hz" => Some(UnitSpec::linear(trimmed, Dimension::Frequency, 1.0)),
        "khz" => Some(UnitSpec::linear(trimmed, Dimension::Frequency, 1e3)),
        "mhz" => Some(UnitSpec::linear(trimmed, Dimension::Frequency, 1e6)),
        "ghz" => Some(UnitSpec::linear(trimmed, Dimension::Frequency, 1e9)),

        // Rates
        "qps" | "rps" | "ops/s" => Some(UnitSpec::linear(trimmed, Dimension::DataRate, 1.0)),
        "kbps" => Some(UnitSpec::linear(trimmed, Dimension::DataRate, 1e3)),
        "mbps" => Some(UnitSpec::linear(trimmed, Dimension::DataRate, 1e6)),
        "gbps" => Some(UnitSpec::linear(trimmed, Dimension::DataRate, 1e9)),

        _ => None,
    }
}

/// Check if two units represent a strict binary-vs-decimal byte discrepancy
/// (e.g., `234.69 MiB` vs `234.69 MB`).
pub fn is_binary_decimal_byte_mismatch(a: &UnitSpec, b: &UnitSpec) -> bool {
    a.dimension == Dimension::Bytes
        && b.dimension == Dimension::Bytes
        && a.is_binary_iec != b.is_binary_iec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_time_and_temperature_and_bytes_accurately() {
        let ms = parse_unit_token("ms").unwrap();
        let s = parse_unit_token("s").unwrap();
        assert!((ms.to_canonical(160.0) - s.to_canonical(0.16)).abs() < 1e-12);

        let c = parse_unit_token("°C").unwrap();
        let f = parse_unit_token("°F").unwrap();
        assert!((c.to_canonical(25.0) - f.to_canonical(77.0)).abs() < 1e-9);

        let mib = parse_unit_token("MiB").unwrap();
        let mb = parse_unit_token("MB").unwrap();
        assert!(is_binary_decimal_byte_mismatch(&mib, &mb));
        assert!((mib.to_canonical(1.0) - 1_048_576.0).abs() < 1e-6);
        assert!((mb.to_canonical(1.0) - 1_000_000.0).abs() < 1e-6);
    }

    #[test]
    fn distinguishes_currencies_and_percent_vs_pp() {
        let usd = parse_currency_prefix("$").unwrap();
        let eur = parse_currency_prefix("EUR").unwrap();
        assert_ne!(usd.dimension, eur.dimension);

        let pct = parse_unit_token("%").unwrap();
        let pp = parse_unit_token("pp").unwrap();
        assert_ne!(pct.dimension, pp.dimension);
    }
}
