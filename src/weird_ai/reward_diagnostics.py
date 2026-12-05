"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Optional


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Validate that window_size is at least 1.
    # 3. For each position, average up to window_size recent values.
    # 4. Return the list of averages.
    list_values = list(values)
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")

    averages = []
    for i in range(len(list_values)):
        start = max(0, i - window_size + 1)
        window = list_values[start:i + 1]
        averages.append(mean(window))

    return averages


def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Handle empty input.
    # 3. Compute count, average, min, max, and std.
    # 4. Return these values in a dictionary.
    values_list = list(values)
    if not values_list:
        return {
            "count": 0,
            "average": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    return {
        "count": len(values_list),
        "average": mean(values_list),
        "min": min(values_list),
        "max": max(values_list),
        "std": pstdev(values_list) if len(values_list) > 1 else 0.0,
    }

def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""

    # TODO:
    # 1. Reuse summarize_values.
    # 2. Return at least average and std.
    summary = summarize_values(advantages)
    return {
        "average": summary["average"],
        "std": summary["std"],
    }

   


def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """

    # TODO:
    # 1. Return None if there are fewer than 2 rewards.
    # 2. Compute reward standard deviation.
    # 3. Return a DiagnosticWarning when std is below min_std.
    # 4. Otherwise return None.
    rewards = list(rewards)
    if len(rewards) < 2:
        return None
    reward_std = pstdev(rewards)
    if reward_std < min_std:
        return DiagnosticWarning(
            code="reward_collapse",
            message=f"Reward standard deviation is very low ({reward_std:.4f}).",
            severity="warning",
            details={"std": reward_std},
        )
    return None


def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""

    # TODO:
    # 1. Split text into lines.
    # 2. Strip whitespace.
    # 3. Keep only non-empty lines.
    split_lines = text.splitlines()
    nonempty_lines = [line.strip() for line in split_lines if line.strip()]
    return nonempty_lines
   


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Normalize lines for comparison.
    # 3. Count repeats beyond their first occurrence.
    # 4. Return repeated_count / total_lines.

    lines = [line.lower() for line in get_nonempty_lines(text)]
    if not lines:
        return 0.0
    seen = set()
    repeated = 0
    for line in lines:
        if line in seen:
            repeated += 1
        else:
            seen.add(line)
    return repeated / len(lines)


def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """

    # TODO:
    # 1. Split text into words.
    # 2. Normalize words by lowercasing and stripping punctuation.
    # 3. Ignore empty tokens.
    # 4. Count repeats beyond their first occurrence.
    # 5. Return repeated_count / total_words.
    text = text.lower()
    words = text.split()
    words = [word.strip(".,!?;:") for word in words if word.strip(".,!?;:")]
    if not words:
        return 0.0
    counts = {}
    repeated_count = 0
    for word in words:
        if word in counts:
            counts[word] += 1
            repeated_count += 1
        else:
            counts[word] = 1

    return repeated_count / len(words)


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""

    # TODO:
    # 1. Count non-empty lines.
    # 2. If reward is high but line count is below min_lines, return a warning.
    # 3. Otherwise return None.

    nonempty_lines = get_nonempty_lines(text)
    if reward > high_reward and len(nonempty_lines) < min_lines:
        return DiagnosticWarning(
            code="short_high_reward",
            message=f"Output is short but has high reward ({reward:.4f}).",
            severity="warning",
            details={"line_count": len(nonempty_lines), "reward": reward},
        )

    return None


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""

    # TODO:
    # 1. Compute repeated line ratio.
    # 2. Compute repeated word ratio.
    # 3. Add warnings when ratios exceed thresholds.
    # 4. Return the warnings.

    line_ratio = repeated_line_ratio(text)
    word_ratio = repeated_word_ratio(text)

    warnings = []
    if line_ratio > max_repeated_line_ratio:
        warnings.append(DiagnosticWarning(
            code="repeated_lines",
            message=f"High line repetition detected ({line_ratio:.4f}).",
            details={"ratio": line_ratio},
        ))
    if word_ratio > max_repeated_word_ratio:
        warnings.append(DiagnosticWarning(
            code="repeated_words",
            message=f"High word repetition detected ({word_ratio:.4f}).",
            details={"ratio": word_ratio},
        ))
    return warnings


def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
    - 0.25 for non-empty output
    - 0.25 for line count within tolerance
    - 0.25 for most lines within length bounds
    - 0.25 for no explanation markers
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Award partial credit using the suggested scoring above.
    # 3. Use default explanation markers such as "here are", "explanation:", and "revised lyrics:".
    # 4. Return a value clamped to [0.0, 1.0].
    if explanation_markers is None:
        explanation_markers = ["here are", "explanation:", "revised lyrics:"]

    lines = get_nonempty_lines(text)
    if not lines:
        return 0.0

    score = 0.25  # non-empty output

    if abs(len(lines) - target_line_count) <= line_tolerance:
        score += 0.25

    in_bounds = sum(min_line_length <= len(l) <= max_line_length for l in lines)
    if in_bounds / len(lines) >= 0.8:  
        score += 0.25

    lowered = text.lower()
    if not any(marker in lowered for marker in explanation_markers):
        score += 0.25

    return max(0.0, min(1.0, score))


def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""

    # TODO:
    # 1. Reject negative weights.
    # 2. Return 0.0 if both weights are zero.
    # 3. Compute weighted average.
    # 4. Clamp the result to [0.0, 1.0].
    if creative_weight < 0 or format_weight < 0:
        raise ValueError("Weights must be non-negative.")
    total_weight = creative_weight + format_weight
    if total_weight == 0:
        return 0.0
    combined_reward = (creative_reward * creative_weight + format_reward_value * format_weight) / total_weight
    return max(0.0, min(1.0, combined_reward))


    raise NotImplementedError("Implement combine_rewards.")


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""

    # TODO:
    # 1. Check for short high-reward output.
    # 2. Check for repetition hacking.
    # 3. Return all warnings.

    warnings = []
    short_high_reward_warning = detect_short_high_reward(
        text, reward, min_lines=min_lines, high_reward=high_reward
    )
    if short_high_reward_warning:
        warnings.append(short_high_reward_warning)

    repetition_warnings = detect_repetition_hacking(text)
    warnings.extend(repetition_warnings)

    return warnings


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""

    # TODO:
    # 1. Summarize rewards.
    # 2. Summarize advantages.
    # 3. Add reward collapse warning if needed.
    # 4. If texts are provided, run rollout diagnostics for each text/reward pair.
    # 5. Return DiagnosticReport.
    reward_summary = summarize_values(rewards)
    advantage_summary = advantage_statistics(advantages)
    reward_collapse_warning = detect_reward_collapse(rewards)
    warnings = []
    if reward_collapse_warning:
        warnings.append(reward_collapse_warning)
    if texts is not None:
        for text, reward in zip(texts, rewards):
            rollout_warnings = diagnose_rollout(text, reward)
            warnings.extend(rollout_warnings)

    return DiagnosticReport(
        reward_count=reward_summary["count"],
        reward_average=reward_summary["average"],
        reward_min=reward_summary["min"],
        reward_max=reward_summary["max"],
        reward_std=reward_summary["std"],
        advantage_average=advantage_summary["average"],
        advantage_std=advantage_summary["std"],
        warnings=warnings,
    )

    


def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""

    # TODO:
    # 1. Include reward count, average, min, max, and std.
    # 2. Include advantage average and std.
    # 3. Include all warnings.
    # 4. If there are no warnings, say so.
    reward_summary = (
        f"Reward Count: {report.reward_count}\n"
        f"Reward Average: {report.reward_average:.4f}\n"
        f"Reward Min: {report.reward_min:.4f}\n"
        f"Reward Max: {report.reward_max:.4f}\n"
        f"Reward Std: {report.reward_std:.4f}\n"
    )
    advantage_summary = (
        f"Advantage Average: {report.advantage_average:.4f}\n"
        f"Advantage Std: {report.advantage_std:.4f}\n"
    )
    warning_summary = "\n".join(str(warning) for warning in report.warnings) if report.warnings else "No warnings."

    return f"{reward_summary}{advantage_summary}{warning_summary}"

