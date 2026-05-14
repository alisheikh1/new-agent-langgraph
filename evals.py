import re
import anthropic
from dataclasses import dataclass, field
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from agent import run_agent


@dataclass
class CountryMentioned(Evaluator[str, str]):
    """Checks if the target country/region name appears in the output."""
    country: str

    def evaluate(self, ctx: EvaluatorContext[str, str]) -> bool:
        return self.country.lower() in ctx.output.lower()


@dataclass
class HasMultipleStories(Evaluator[str, str]):
    """Checks that the output contains at least min_stories distinct news items."""
    min_stories: int = 3

    def evaluate(self, ctx: EvaluatorContext[str, str]) -> bool:
        numbered = len(re.findall(r'^\d+[\.\)]\s', ctx.output, re.MULTILINE))
        bullets = len(re.findall(r'^[-•*]\s', ctx.output, re.MULTILINE))
        bold_headlines = len(re.findall(r'\*\*[^*]+\*\*', ctx.output))
        return max(numbered, bullets, bold_headlines) >= self.min_stories


@dataclass
class NewsQualityJudge(Evaluator[str, str]):
    """Uses Claude Haiku to score the quality of the news summary (0.0 – 1.0)."""
    country: str
    days: int

    def evaluate(self, ctx: EvaluatorContext[str, str]) -> float:
        client = anthropic.Anthropic()
        prompt = f"""Rate this news summary on a scale from 0.0 to 1.0 using these criteria:
- 0.0–0.3: off-topic, wrong country, or only 1 story
- 0.4–0.6: correct country but sparse, missing key stories, or poorly organized
- 0.7–0.9: covers {self.country} news from roughly the last {self.days} days with multiple distinct stories
- 1.0: excellent coverage of {self.country} — well-organized, multiple stories, clear summaries

News summary to evaluate:
{ctx.output}

Respond with ONLY a decimal number between 0.0 and 1.0. No explanation."""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            score = float(response.content[0].text.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            return 0.5


def task(query: str) -> str:
    return run_agent(query)


def create_dataset() -> Dataset:
    return Dataset(
        name="news_agent_evals",
        cases=[
            Case(
                name="canada_7_days",
                inputs="Tell me the top news related to current affairs for the last 7 days for the country of Canada",
                evaluators=[
                    CountryMentioned(country="Canada"),
                    HasMultipleStories(min_stories=3),
                    NewsQualityJudge(country="Canada", days=7),
                ],
            ),
            Case(
                name="uk_3_days",
                inputs="What are the major news stories from the United Kingdom in the last 3 days?",
                evaluators=[
                    CountryMentioned(country="United Kingdom"),
                    HasMultipleStories(min_stories=2),
                    NewsQualityJudge(country="United Kingdom", days=3),
                ],
            ),
            Case(
                name="japan_14_days",
                inputs="Give me a summary of the top current affairs news for Japan over the last 14 days",
                evaluators=[
                    CountryMentioned(country="Japan"),
                    HasMultipleStories(min_stories=3),
                    NewsQualityJudge(country="Japan", days=14),
                ],
            ),
            Case(
                name="southeast_asia_7_days",
                inputs="What are the key news stories from Southeast Asia in the last 7 days?",
                evaluators=[
                    HasMultipleStories(min_stories=3),
                    NewsQualityJudge(country="Southeast Asia", days=7),
                ],
            ),
        ],
    )


if __name__ == "__main__":
    dataset = create_dataset()
    report = dataset.evaluate_sync(task)
    report.print(include_input=True)
