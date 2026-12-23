# AI Résumé Analyzer

A FastAPI service for comparing a résumé with a job description. It answers two questions separately. How similar are the documents in meaning? Which skills are named in the job description but absent from the résumé?

[Try the keyword demo](https://sabid-mahmud.vercel.app/#work) · [Read the API code](app.py)

## Example

Send a JSON request to `POST /analyze`.

```json
{
  "resume_text": "I built a FastAPI service in Python and used SQL to analyze data.",
  "job_text": "We use Python, SQL and Docker to deliver data services."
}
```

The keyword comparison returns `["docker"]` in `missing_skills`. Python and SQL appear in both inputs. FastAPI appears only in the résumé, so it adds no missing requirement.

## How the results work

| Response fields | Implementation |
| --- | --- |
| `similarity`, `match_percent` | Sentence Transformers encodes each text with `all-MiniLM-L6-v2`. Scikit-learn calculates cosine similarity. The percentage is that value multiplied by 100 and rounded to two decimal places. |
| `resume_skills`, `job_skills` | `extract_skills` checks each input against a fixed vocabulary using case-insensitive matching. |
| `missing_skills` | `compute_missing_skills` returns recognized job skills that the résumé did not mention. |

## Run locally

Use a Python environment with the dependencies listed in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

The first startup downloads the model if it is missing from the local cache. Open [the interactive API docs](http://127.0.0.1:8000/docs), expand **POST /analyze**, choose **Try it out** and paste the example above.

## Interpreting a result

The similarity score measures text similarity. It cannot predict hiring outcomes. The vocabulary can miss synonyms, punctuation-heavy names and skills outside the list. The browser demo illustrates only keyword coverage. The Python service runs both comparisons.
