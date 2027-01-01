"""Prompt construction for Figures 3–10."""

from dataclasses import dataclass
from importlib.resources import files
import json
import re


ANSWER_CUE = re.compile(r"\b(?:so\s+)?the answer is\b\s*:?\s*", re.IGNORECASE)
STOPS = ("\n\n", "\nQuestion:", "\nContext:")
SEAKR_STOPS = ("\n\n", "\nQuestion:", "\nContext")
SEAKR_ANSWER = re.compile(r"the answer is(?:\s*:\s*)?(.*?)[,.]|[.?!]\s*([^?!]*?)\s+is the answer\b",
                          re.IGNORECASE | re.DOTALL)
CUE = "So the answer is"
FINAL_CUE = re.compile(r"\bso\s+the answer is\b", re.IGNORECASE)


@dataclass(frozen=True)
class Prompt:
    text: str
    # Only these character ranges can contribute prefix tokens to QRSR.
    prefix_spans: tuple[tuple[int, int], ...] = ()


class Prompts:
    examples_path = "icl_examples.json"

    def __init__(self, dataset, n_shot):
        self.dataset = dataset
        self.n_shot = n_shot
        examples = json.loads(files("pdrag").joinpath(self.examples_path).read_text(encoding="utf-8"))
        selected = examples.get(dataset, examples["simple"])[:n_shot]
        self.demos = self.format_demos(selected)

    @staticmethod
    def format_demos(selected):
        return "".join(
            f"Question: {row['question']}\nAnswer: "
            + "\n".join(row["cot"])
            + f"\n{CUE} {row['answer'].rstrip('.')}.\n\n"
            for row in selected
        )

    @staticmethod
    def documents(documents):
        return "\n".join(f"[{index}]. {doc.text}" for index, doc in enumerate(documents, 1))

    def step(self, question, reasoning, documents=(), *, continuation=""):
        text = self.demos + "Context:\n"
        context = "\n".join(reasoning)
        context_span = (len(text), len(text) + len(context))
        text += context + "\n"
        if documents:
            text += f"Refined Evidence:\n{self.documents(documents)}\nAnswer in the same format as before.\n"
        text += "Question: "
        question_span = (len(text), len(text) + len(question))
        response = f" {continuation}" if continuation else ""
        return Prompt(text + question + "\nAnswer:" + response, (context_span, question_span))

    def from_reasoning(self, question, reasoning):
        steps = "\n".join(reasoning)
        previous = list(ANSWER_CUE.finditer(steps))
        if previous:
            steps = steps[:previous[-1].start()].rstrip()
        continuation = f"{steps}\n" if steps else ""
        return Prompt(f"{self.demos}Question: {question}\nAnswer:\n{continuation}{CUE}")

    def from_knowledge(self, question, documents):
        return Prompt(
            f"{self.demos}Context:\n{self.documents(documents)}\n"
            f"Answer in the same format as before.\nQuestion: {question}\nAnswer:"
        )


class SeaKRPrompts(Prompts):
    examples_path = "seakr_examples.json"

    @staticmethod
    def format_demos(selected):
        demos = []
        for item in selected:
            steps = " ".join(f"{step.replace('.', ' ').strip()}." for step in item["cot"])
            demos.append(f"Question: {item['question']}\nAnswer: {steps} {CUE} {item['answer'].rstrip('.')}.")
        return "\n\n".join(demos) + "\n\n"

    def step(self, question, reasoning, documents=()):
        text = self.demos
        if documents:
            context = "\n".join(f"[{i}] {doc if isinstance(doc, str) else doc.text}"
                                for i, doc in enumerate(documents, 1))
            text += f"Context: {context}\n"
        text += "Answer in the same format as before. \nQuestion: "
        question_span = (len(text), len(text) + len(question))
        text += question + "\nAnswer: "
        start = len(text)
        text += " ".join(f"{step.replace('.', '')}." for step in reasoning)
        return Prompt(text, (question_span, (start, len(text))))


def seakr_answer(text):
    match = SEAKR_ANSWER.search(text)
    return (match[1] or match[2] or "").strip() if match else ""


def extract_answer(text, *, cue_in_prompt=False):
    matches = list(ANSWER_CUE.finditer(text))
    if matches:
        text = text[matches[-1].end():]
    elif not cue_in_prompt:
        return ""
    lines = text.strip().splitlines()
    return lines[0].strip().rstrip(".") if lines else ""
