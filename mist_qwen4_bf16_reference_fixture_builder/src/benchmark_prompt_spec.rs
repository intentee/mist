use crate::benchmark_prompt_format::BenchmarkPromptFormat;

/// Static prompt specification for Tier 2 distributional fidelity and Tier 3 multiple-choice benchmarks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BenchmarkPromptSpec {
    pub prompt_id: &'static str,
    pub category: &'static str,
    pub format: BenchmarkPromptFormat,
    pub expected_choice: Option<&'static str>,
}

impl BenchmarkPromptSpec {
    const SUITE: &'static [Self] = &[
        Self {
            prompt_id: "tier2_chat_count_1_to_5",
            category: "tier2_chat",
            format: BenchmarkPromptFormat::ChatUserTurn {
                user_text: "Count from 1 to 5, separated by commas.",
                close_thinking: true,
                assistant_prefix: "",
            },
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_chat_count_1_to_5_mid",
            category: "tier2_chat",
            format: BenchmarkPromptFormat::ChatUserTurn {
                user_text: "Count from 1 to 5, separated by commas.",
                close_thinking: true,
                assistant_prefix: "1, 2,",
            },
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_thinking_math",
            category: "tier2_thinking",
            format: BenchmarkPromptFormat::ChatUserTurn {
                user_text: "What is 17 + 25?",
                close_thinking: false,
                assistant_prefix: "",
            },
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_math_equation",
            category: "tier2_math",
            format: BenchmarkPromptFormat::RawText(
                "A store sells notebooks for $3 each and pens for $2 each. If Maya buys 4 notebooks and 5 pens, her total cost is $",
            ),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_code_rust",
            category: "tier2_code",
            format: BenchmarkPromptFormat::RawText(
                "```rust\nfn binary_search(sorted: &[i32], target: i32) -> Option<usize> {\n    let mut low = 0;\n    let mut high = sorted.len();\n    while low < high {\n        let mid = low + (high - low) / 2;\n        match sorted[mid].cmp(&target) {\n            std::cmp::Ordering::Equal => return Some(mid),\n",
            ),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_code_sql",
            category: "tier2_code",
            format: BenchmarkPromptFormat::RawText(
                "SELECT department, COUNT(*) AS employee_count FROM employees WHERE active = TRUE GROUP BY",
            ),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_fact_geography",
            category: "tier2_fact",
            format: BenchmarkPromptFormat::RawText("The capital city of Japan is"),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_fact_physics",
            category: "tier2_fact",
            format: BenchmarkPromptFormat::RawText(
                "According to Newton's second law of motion, force equals mass multiplied by",
            ),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_multilingual_pl",
            category: "tier2_multilingual",
            format: BenchmarkPromptFormat::RawText("Stolicą Polski jest"),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_multilingual_zh",
            category: "tier2_multilingual",
            format: BenchmarkPromptFormat::RawText("太阳系中体积最大的行星是"),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_json_structured",
            category: "tier2_structured",
            format: BenchmarkPromptFormat::RawText(
                "Output valid JSON for France:\n{\"country\": \"France\", \"capital\": \"",
            ),
            expected_choice: None,
        },
        Self {
            prompt_id: "tier2_tool_xml",
            category: "tier2_tool_call",
            format: BenchmarkPromptFormat::ChatUserTurn {
                user_text: "Check weather in Tokyo.",
                close_thinking: true,
                assistant_prefix: "<tool_call>\n<function=get_weather>\n<parameter=city>",
            },
            expected_choice: None,
        },
        Self {
            prompt_id: "arc_01",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?\nA. Planetary density will decrease.\nB. Planetary years will become longer.\nC. Planetary days will become shorter.\nD. Planetary gravity will become stronger.",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_02",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which group of organisms contains only consumers?\nA. hawks, lizards, chipmunks\nB. acorns, squirrels, rabbits\nC. grass, chipmunks, eagles\nD. mice, squirrels, grass",
            ),
            expected_choice: Some("A"),
        },
        Self {
            prompt_id: "arc_03",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: What is the primary cause of the seasons on Earth?\nA. Earth's distance from the Sun\nB. the tilt of Earth's axis\nC. the speed of Earth's rotation\nD. the gravitational pull of the Moon",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_04",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: When water freezes into ice, which property changes?\nA. its chemical formula\nB. its mass\nC. its volume\nD. its number of atoms",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_05",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which substance is a good conductor of electricity?\nA. rubber\nB. glass\nC. copper\nD. wood",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_06",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: A student mixes salt into warm water until it completely dissolves. How can the student best separate the salt from the water?\nA. filter the mixture through paper\nB. use a magnet to attract the salt\nC. boil the water until it evaporates\nD. let the mixture sit so salt floats",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_07",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which organelle is primarily responsible for photosynthesis in plant cells?\nA. mitochondrion\nB. chloroplast\nC. ribosome\nD. lysosome",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_08",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: A rock is dropped from a cliff. Ignoring air resistance, what happens to its kinetic energy as it falls?\nA. It decreases steadily.\nB. It stays constant.\nC. It increases as potential energy decreases.\nD. It converts into chemical energy.",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_09",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which process directly adds oxygen to Earth's atmosphere?\nA. cellular respiration\nB. combustion of fossil fuels\nC. photosynthesis by plants and algae\nD. volcanic eruptions",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_10",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Why does a metal spoon left in a pot of hot soup become hot at the handle?\nA. conduction\nB. convection\nC. radiation\nD. condensation",
            ),
            expected_choice: Some("A"),
        },
        Self {
            prompt_id: "arc_11",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which gas makes up approximately 78% of Earth's atmosphere?\nA. oxygen\nB. carbon dioxide\nC. argon\nD. nitrogen",
            ),
            expected_choice: Some("D"),
        },
        Self {
            prompt_id: "arc_12",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Fossils of marine shells are found high in a mountain range. What does this evidence best indicate?\nA. The shells were carried there by wind.\nB. The area was once covered by an ocean and later uplifted.\nC. Marine animals evolved to live on mountain peaks.\nD. Glaciers created the shells from limestone.",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_13",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which type of rock forms directly from the cooling and solidification of magma or lava?\nA. sedimentary\nB. metamorphic\nC. igneous\nD. conglomerate",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_14",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: In a balanced chemical reaction, the total mass of the products compared to the reactants is always:\nA. greater\nB. smaller\nC. equal\nD. zero",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_15",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which wave property determines the pitch of a sound?\nA. amplitude\nB. frequency\nC. speed in vacuum\nD. polarization",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_16",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: A compass needle points north because it aligns with:\nA. Earth's gravitational field\nB. Earth's magnetic field\nC. prevailing trade winds\nD. ocean currents",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_17",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which of the following is an example of a chemical change rather than a physical change?\nA. melting butter\nB. tearing paper\nC. rusting iron\nD. dissolving sugar",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_18",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: What happens to the gravitational force between two objects if the distance between them is doubled?\nA. It doubles.\nB. It is cut in half.\nC. It becomes one-fourth as strong.\nD. It becomes four times stronger.",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_19",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which human body system is primarily responsible for transporting oxygen and nutrients to cells?\nA. digestive system\nB. circulatory system\nC. skeletal system\nD. excretory system",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_20",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Why can astronauts on the Moon not hear sounds traveling through the air around them?\nA. Gravity is too weak to pull sound waves.\nB. The Moon has no atmosphere to carry sound waves.\nC. Temperatures are too cold for vibrations.\nD. Sunlight cancels out sound waves.",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_21",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: If a circuit contains two identical light bulbs in series and one bulb burns out, what happens to the other bulb?\nA. It shines brighter.\nB. It stays the same brightness.\nC. It goes out.\nD. It blinks on and off.",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_22",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which phase change releases thermal energy to the surroundings?\nA. melting\nB. evaporation\nC. sublimation\nD. condensation",
            ),
            expected_choice: Some("D"),
        },
        Self {
            prompt_id: "arc_23",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: What determines the atomic number of an element?\nA. the number of neutrons\nB. the number of protons\nC. the sum of protons and neutrons\nD. the number of valence shells",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "arc_24",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which layer of Earth lies directly beneath the crust?\nA. inner core\nB. outer core\nC. mantle\nD. stratosphere",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "arc_25",
            category: "arc_challenge",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: A white shirt feels cooler than a black shirt on a sunny day primarily because the white shirt:\nA. absorbs more infrared radiation\nB. reflects more visible light\nC. conducts heat faster into the skin\nD. has a higher specific heat capacity",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_01",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: For a one-dimensional quantum harmonic oscillator of angular frequency omega, what is the energy spacing between adjacent eigenstates?\nA. (1/2) * hbar * omega\nB. hbar * omega\nC. 2 * hbar * omega\nD. (3/2) * hbar * omega",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_02",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which enzyme synthesizes the RNA primer required to initiate DNA replication on the lagging strand in bacteria?\nA. DNA ligase\nB. DNA helicase\nC. primase (DnaG)\nD. topoisomerase I",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "gpqa_03",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: In an ideal Carnot heat engine operating between a hot reservoir at 600 K and a cold reservoir at 300 K, what is the maximum theoretical thermal efficiency?\nA. 25%\nB. 50%\nC. 66.7%\nD. 75%",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_04",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: In organic chemistry, an SN2 reaction at a single chiral center proceeds with:\nA. retention of configuration\nB. complete racemization\nC. inversion of configuration\nD. elimination of a beta proton",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "gpqa_05",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: According to Noether's theorem, invariance of a physical system's Lagrangian under time translations corresponds to conservation of:\nA. linear momentum\nB. angular momentum\nC. electric charge\nD. energy",
            ),
            expected_choice: Some("D"),
        },
        Self {
            prompt_id: "gpqa_06",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: What is the order of the alternating group A_4?\nA. 6\nB. 12\nC. 24\nD. 4",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_07",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: In special relativity, a particle with rest mass m moves at speed v = 0.6c. What is its Lorentz factor gamma?\nA. 1.25\nB. 1.50\nC. 1.67\nD. 2.00",
            ),
            expected_choice: Some("A"),
        },
        Self {
            prompt_id: "gpqa_08",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: Which molecular geometry corresponds to a central atom with 4 bonding pairs and 0 lone pairs (sp3 hybridization)?\nA. square planar\nB. trigonal pyramidal\nC. tetrahedral\nD. seesaw",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "gpqa_09",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: The eigenvalues of every real symmetric matrix are guaranteed to be:\nA. purely imaginary\nB. strictly positive\nC. real\nD. integers",
            ),
            expected_choice: Some("C"),
        },
        Self {
            prompt_id: "gpqa_10",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: In Maxwell's equations in vacuum, which equation implies the non-existence of magnetic monopoles?\nA. div(E) = 0\nB. div(B) = 0\nC. curl(E) = -dB/dt\nD. curl(B) = mu0 * eps0 * dE/dt",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_11",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: During aerobic glycolysis of one molecule of glucose in the cytoplasm, what is the net yield of ATP molecules?\nA. 1\nB. 2\nC. 4\nD. 32",
            ),
            expected_choice: Some("B"),
        },
        Self {
            prompt_id: "gpqa_12",
            category: "gpqa",
            format: BenchmarkPromptFormat::MultipleChoiceQuestion(
                "Question: What is the Fourier transform of a Gaussian function exp(-a * t^2) with a > 0?\nA. a rectangular pulse\nB. a Lorentzian function\nC. another Gaussian function\nD. a Dirac delta function",
            ),
            expected_choice: Some("C"),
        },
    ];

    /// Returns the canonical Tier 2 distributional fidelity prompts + Tier 3 ARC-Challenge (25) and GPQA (12) probes.
    #[must_use]
    pub const fn canonical_suite() -> &'static [Self] {
        Self::SUITE
    }
}
