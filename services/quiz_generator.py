import json
import re
import logging
import requests
from typing import List, Dict, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class OllamaServiceError(Exception):
    """Raised when Ollama LLM is offline or returns an error."""
    pass

class QuizGenerationError(Exception):
    """Raised when LLM fails to generate valid quiz questions."""
    pass

class QuizGenerator:
    """
    Service for generating multiple-choice questions (MCQs) using Ollama LLM and LangChain.
    """

    @classmethod
    def check_ollama_status(cls, base_url: str = "http://localhost:11434") -> bool:
        """
        Checks if local Ollama server is running and accessible.
        """
        try:
            response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
            return response.status_code == 200
        except Exception:
            return False

    @classmethod
    def get_available_models(cls, base_url: str = "http://localhost:11434") -> List[str]:
        """
        Fetches installed Ollama models list.
        """
        try:
            response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3)
            if response.status_code == 200:
                data = response.json()
                return [m.get("name") for m in data.get("models", [])]
        except Exception:
            pass
        return []

    @classmethod
    def generate_quiz(
        cls,
        context_text: str,
        num_questions: int = 10,
        model_name: str = "llama3.2:1b",
        base_url: str = "http://localhost:11434"
    ) -> List[Dict[str, Any]]:
        """
        Generates MCQs based on document context text using local Ollama LLM.
        """
        # Step 1: Check if Ollama is running
        if not cls.check_ollama_status(base_url):
            logger.error(f"[ERROR] Ollama request failed: Ollama service is not running at {base_url}")
            raise OllamaServiceError(
                f"Ollama is not running locally at {base_url}. "
                "Please start the Ollama service using 'ollama serve' command in your terminal."
            )

        # Step 2: Validate model exists
        available_models = cls.get_available_models(base_url)
        if available_models and model_name not in available_models:
            matching = [m for m in available_models if m.startswith(model_name) or model_name.startswith(m.split(':')[0])]
            if matching:
                model_name = matching[0]
            else:
                logger.error(f"[ERROR] Ollama request failed: Model '{model_name}' not found. Available: {available_models}")
                raise OllamaServiceError(
                    f"Ollama model '{model_name}' is not installed. "
                    f"Available models: {available_models}. Please run 'ollama pull {model_name}' in your terminal."
                )

        # Step 3: Build strict JSON prompt
        prompt = cls._build_prompt(context_text, num_questions)

        # Step 4: Invoke LLM
        logger.info(f"[INFO] Invoking Ollama model '{model_name}' for {num_questions} questions")
        raw_response = cls._call_ollama(prompt, model_name=model_name, base_url=base_url, num_questions=num_questions)

        # Step 5: Parse & validate JSON quiz output
        quiz_data = cls._parse_quiz_json(raw_response, num_questions)

        return quiz_data

    @classmethod
    def _build_prompt(cls, context: str, num_questions: int) -> str:
        return f"""You are an exam question generator. Read the study document context and output exactly {num_questions} multiple-choice questions (MCQs) in JSON format.

STUDY DOCUMENT CONTEXT:
{context[:2500]}

REQUIREMENTS:
1. Output ONLY a valid JSON array containing {num_questions} objects.
2. Do NOT write conversational intros or text outside the JSON array.
3. Each question object MUST include: question_num, question, option_a, option_b, option_c, option_d, correct_answer, explanation.

REQUIRED JSON FORMAT:
[
  {{
    "question_num": 1,
    "question": "Question text here?",
    "option_a": "First Choice",
    "option_b": "Second Choice",
    "option_c": "Third Choice",
    "option_d": "Fourth Choice",
    "correct_answer": "A. First Choice",
    "explanation": "Brief reason why A is correct."
  }}
]"""

    @classmethod
    def _call_ollama(cls, prompt: str, model_name: str, base_url: str, num_questions: int = 10) -> str:
        """
        Calls Ollama REST API with fast CPU parameters and fallback to LangChain.
        """
        try:
            endpoint = f"{base_url.rstrip('/')}/api/generate"
            max_tokens = min(1600, max(500, num_questions * 130))
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": max_tokens,
                    "top_k": 20,
                    "top_p": 0.9
                }
            }
            res = requests.post(endpoint, json=payload, timeout=180)
            if res.status_code == 200:
                response_text = res.json().get("response", "")
                if response_text and len(response_text.strip()) > 0:
                    return response_text
                else:
                    logger.error("[ERROR] Ollama request failed: Empty response text returned")
                    raise QuizGenerationError("Ollama returned an empty response.")
            else:
                logger.error(f"[ERROR] Ollama request failed: HTTP {res.status_code} - {res.text}")
                raise OllamaServiceError(f"Ollama API returned HTTP {res.status_code}: {res.text}")
        except requests.exceptions.Timeout:
            logger.error("[ERROR] Ollama request failed: Connection timed out")
            raise OllamaServiceError("Ollama generation timed out. Try generating 5 questions or select 'llama3.2:1b'.")
        except requests.exceptions.ConnectionError:
            logger.error(f"[ERROR] Ollama request failed: Connection refused at {base_url}")
            raise OllamaServiceError(f"Cannot connect to Ollama at {base_url}. Ensure Ollama is running.")
        except Exception as e:
            try:
                from langchain_ollama import OllamaLLM
                llm = OllamaLLM(base_url=base_url, model=model_name, temperature=0.1)
                return llm.invoke(prompt)
            except Exception as lc_err:
                logger.error(f"[ERROR] Ollama LLM call failed: {str(e)} / LangChain: {str(lc_err)}")
                raise QuizGenerationError(f"LLM generation failed: {str(e)}")

    @classmethod
    def _parse_quiz_json(cls, raw_text: str, expected_count: int) -> List[Dict[str, Any]]:
        """
        Multi-stage ultra-robust JSON parser.
        """
        if not raw_text or not raw_text.strip():
            raise QuizGenerationError("LLM returned an empty response.")

        clean_text = raw_text.replace("```json", "").replace("```", "").strip()

        # Method 1: Direct JSON load
        try:
            data = json.loads(clean_text)
            if isinstance(data, list) and len(data) > 0:
                logger.info("[INFO] Successfully parsed direct LLM JSON array")
                return cls._normalize_quiz_list(data)
        except Exception:
            pass

        # Method 2: Bracket Slicing [...]
        start_idx = clean_text.find('[')
        end_idx = clean_text.rfind(']')
        if start_idx != -1 and end_idx > start_idx:
            json_substr = clean_text[start_idx:end_idx + 1]
            try:
                data = json.loads(json_substr)
                if isinstance(data, list) and len(data) > 0:
                    logger.info("[INFO] Successfully parsed sliced LLM JSON array")
                    return cls._normalize_quiz_list(data)
            except Exception:
                pass

        # Method 3: Regex JSON block extraction {...}
        logger.info("[INFO] Extracting individual question JSON blocks")
        object_matches = re.findall(r'\{[^{}]*\}', clean_text, re.DOTALL)
        parsed_objects = []
        for obj_str in object_matches:
            try:
                obj = json.loads(obj_str)
                if isinstance(obj, dict) and "question" in obj:
                    parsed_objects.append(obj)
            except Exception:
                continue

        if parsed_objects:
            logger.info(f"[INFO] Assembled {len(parsed_objects)} question blocks from LLM text")
            return cls._normalize_quiz_list(parsed_objects)

        # Method 4: Plain-text heuristic parser
        fallback_list = cls._parse_text_heuristics(clean_text, expected_count)
        if fallback_list:
            logger.info(f"[INFO] Heuristic parser parsed {len(fallback_list)} questions")
            return cls._normalize_quiz_list(fallback_list)

        logger.error("[ERROR] JSON Parsing failed on raw LLM output")
        raise QuizGenerationError(
            "Failed to parse LLM response into quiz questions. "
            "Please click 'Generate Quiz Now' again or select model 'llama3.2:1b'."
        )

    @classmethod
    def _normalize_quiz_list(cls, quiz_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalizes question dictionaries for maximum frontend compatibility.
        """
        normalized = []
        for idx, q in enumerate(quiz_list, start=1):
            q_num = q.get("question_num", q.get("question_number", idx))
            question_text = q.get("question", f"Question {idx}")
            
            opts = q.get("options", {})
            if isinstance(opts, dict):
                opt_a = q.get("option_a", opts.get("A", q.get("a", "Option A")))
                opt_b = q.get("option_b", opts.get("B", q.get("b", "Option B")))
                opt_c = q.get("option_c", opts.get("C", q.get("c", "Option C")))
                opt_d = q.get("option_d", opts.get("D", q.get("d", "Option D")))
            else:
                opt_a = q.get("option_a", "Option A")
                opt_b = q.get("option_b", "Option B")
                opt_c = q.get("option_c", "Option C")
                opt_d = q.get("option_d", "Option D")

            correct = q.get("correct_answer", q.get("correct", q.get("answer", "A")))
            explanation = q.get("explanation", "Refer to study document for context.")

            normalized.append({
                "question_num": q_num,
                "question": question_text,
                "option_a": opt_a,
                "option_b": opt_b,
                "option_c": opt_c,
                "option_d": opt_d,
                "options": {
                    "A": opt_a,
                    "B": opt_b,
                    "C": opt_c,
                    "D": opt_d
                },
                "correct_answer": str(correct),
                "explanation": str(explanation)
            })
        return normalized

    @classmethod
    def _parse_text_heuristics(cls, text: str, count: int) -> List[Dict[str, Any]]:
        """
        Plain-text Q1, Q2 block parser.
        """
        results = []
        blocks = re.split(r'\n(?=Q\d+[\.:\s]|Question\s+\d+[\.:\s])', text)
        for idx, block in enumerate(blocks, start=1):
            if not block.strip():
                continue
            lines = [l.strip() for l in block.split('\n') if l.strip()]
            if not lines:
                continue
            
            question_str = lines[0]
            opt_a, opt_b, opt_c, opt_d = "Option A", "Option B", "Option C", "Option D"
            correct = "A"
            explanation = "Refer to study document for details."

            for line in lines[1:]:
                if re.match(r'^A[\.:\)]', line, re.I): opt_a = line
                elif re.match(r'^B[\.:\)]', line, re.I): opt_b = line
                elif re.match(r'^C[\.:\)]', line, re.I): opt_c = line
                elif re.match(r'^D[\.:\)]', line, re.I): opt_d = line
                elif "correct" in line.lower() or "answer" in line.lower(): correct = line

            results.append({
                "question_num": idx,
                "question": question_str,
                "option_a": opt_a,
                "option_b": opt_b,
                "option_c": opt_c,
                "option_d": opt_d,
                "correct_answer": correct,
                "explanation": explanation
            })
        return results
