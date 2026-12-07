import os
import json
import time
import requests
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")

API_URL = "http://127.0.0.1:8000/chat"

DATASET_PATH = ROOT_DIR / "evaluation" / "answer_dataset.json"

OUTPUT_PATH = ROOT_DIR / "evaluation" / "answer_results.json"

MODEL_NAME = "gemini-2.5-flash"

RETRIEVAL_STRATEGY = "hybrid"

TOP_K = 4

FILE_ID = 1

DELAY_SECONDS = 2


# ============================================================
# JSON RESPONSE PARSER
# ============================================================


def extract_json_response(content):
    """Convert Gemini response content into a JSON dictionary."""

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)

        content = "\n".join(text_parts)

    if isinstance(content, dict):
        return content

    if not isinstance(content, str):
        raise ValueError(f"Unexpected Gemini response type: {type(content)}")

    content = content.strip()

    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()

    return json.loads(content)


# ============================================================
# INITIALIZE GEMINI JUDGE
# ============================================================

llm = ChatGoogleGenerativeAI(model=MODEL_NAME, response_mime_type="application/json")


# ============================================================
# LOAD DATASET
# ============================================================


def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# GET RAG RESPONSE
# ============================================================


def get_rag_response(question):

    payload = {
        "question": question,
        "model": MODEL_NAME,
        "retrieval_strategy": RETRIEVAL_STRATEGY,
        "top_k": TOP_K,
        "metadata_filter": {"file_id": FILE_ID},
    }

    response = requests.post(API_URL, json=payload, timeout=180)

    response.raise_for_status()

    return response.json()


# ============================================================
# GEMINI-BASED ANSWER EVALUATION
# ============================================================


def evaluate_answer(question, reference_answer, generated_answer, contexts):

    context_text = "\n\n".join(contexts)

    system_prompt = """
You are an expert evaluator for Retrieval-Augmented Generation systems.

Evaluate the generated answer using the question, reference answer,
and retrieved document context.

Give each metric a score between 1 and 5.

METRICS:

1. faithfulness:
Does the generated answer contain claims supported by retrieved context?
5 = All factual claims are supported.
1 = Mostly unsupported or fabricated.

2. answer_relevancy:
Does the answer directly address the question?
5 = Completely relevant.
1 = Irrelevant.

3. context_precision:
How much of the retrieved context is relevant to answering the question?
5 = Nearly all context is relevant.
1 = Almost none is relevant.

4. context_recall:
Does the retrieved context contain the information needed to answer
the question according to the reference answer?
5 = Nearly all required information is present.
1 = Almost none is present.

5. answer_correctness:
How accurately does the generated answer match the reference answer?
5 = Factually equivalent and complete.
1 = Incorrect.

IMPORTANT:
- Evaluate only using the supplied context and reference answer.
- Do not reward unsupported claims.
- Do not penalize an answer for using different wording.
- If context is empty, give context_precision and context_recall a score of 1
  only when the question genuinely requires no retrieved context.
- Return valid JSON only.

Required JSON format:

{
    "faithfulness": 1,
    "answer_relevancy": 1,
    "context_precision": 1,
    "context_recall": 1,
    "answer_correctness": 1,
    "reason": "Short explanation"
}
"""

    user_prompt = f"""
QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

GENERATED ANSWER:
{generated_answer}

RETRIEVED CONTEXT:
{context_text}
"""

    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    result = extract_json_response(response.content)

    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]

    for metric in metrics:

        score = float(result[metric])

        if not 1 <= score <= 5:
            raise ValueError(f"Invalid score for {metric}: {score}")

        result[metric] = score

    return result


# ============================================================
# EVALUATION PIPELINE
# ============================================================


def run_evaluation():

    dataset = load_dataset()

    results = []

    total = len(dataset)

    print(f"\nStarting answer evaluation: {total} questions\n")

    for index, item in enumerate(dataset, start=1):

        question_id = item["id"]

        question = item["question"]

        print(f"[{index}/{total}] Evaluating {question_id}")

        try:

            rag_response = get_rag_response(question)

            generated_answer = rag_response.get("answer", "")

            sources = rag_response.get("sources", [])

            contexts = [
                source.get("content", "") for source in sources if source.get("content")
            ]

            scores = evaluate_answer(
                question=question,
                reference_answer=item["reference_answer"],
                generated_answer=generated_answer,
                contexts=contexts,
            )

            result = {
                "id": question_id,
                "question": question,
                "reference_answer": item["reference_answer"],
                "generated_answer": generated_answer,
                "retrieved_contexts": contexts,
                "retrieved_sources": sources,
                "relevant_chunk_ids": item["relevant_chunk_ids"],
                "scores": scores,
            }

            results.append(result)

            print(
                f"  Faithfulness: {scores['faithfulness']} | "
                f"Relevancy: {scores['answer_relevancy']} | "
                f"Correctness: {scores['answer_correctness']}"
            )

        except Exception as error:

            print(f"  ERROR: {error}")

            results.append(
                {"id": question_id, "question": question, "error": str(error)}
            )

        # Save progress after every question
        with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

            json.dump(results, file, indent=4, ensure_ascii=False)

        time.sleep(DELAY_SECONDS)

    print("\nEvaluation completed.")

    calculate_summary(results)


# ============================================================
# SUMMARY
# ============================================================


def calculate_summary(results):

    metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]

    successful = [result for result in results if "scores" in result]

    if not successful:

        print("No successful evaluations.")
        return

    summary = {}

    print("\n========== EVALUATION SUMMARY ==========\n")

    for metric in metrics:

        average = sum(result["scores"][metric] for result in successful) / len(
            successful
        )

        summary[metric] = round(average, 3)

        print(f"{metric}: {average:.3f}/5")

    summary["evaluated_questions"] = len(successful)

    summary["failed_questions"] = len(results) - len(successful)

    output = {"summary": summary, "results": results}

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(output, file, indent=4, ensure_ascii=False)

    print(f"\nResults saved to: {OUTPUT_PATH}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_evaluation()
