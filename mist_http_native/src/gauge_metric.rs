use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

pub struct GaugeMetric<TValue> {
    pub metric_name: &'static str,
    pub value: TValue,
}

impl<TValue: Display> Display for GaugeMetric<TValue> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        let Self { metric_name, value } = self;

        writeln!(
            formatter,
            "# TYPE {metric_name} gauge\n{metric_name} {value}"
        )
    }
}
