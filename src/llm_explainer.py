import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

ANOMALY_PROMPT = """
You are an AI facility diagnostics assistant for an energy management system.

An anomaly has been detected in the energy consumption data.

## Anomaly Details
- Timestamp: {timestamp}
- Actual Consumption: {actual_mw:.2f} MW
- Predicted Consumption: {predicted_mw:.2f} MW
- Deviation: {deviation_pct:.2f}% above/below prediction
- Prediction Interval: [{lower_bound:.2f}, {upper_bound:.2f}] MW

## Context at Time of Anomaly
- Hour of Day: {hour}
- Day of Week: {day_of_week}
- Is Weekend: {is_weekend}
- Is Holiday: {is_holiday}

## Top Contributing Features (from SHAP model analysis)
{shap_context}

## Your Task
Provide a decision-support diagnostic in JSON format with exactly these keys:
- "root_cause": A specific likely root cause (e.g., "HVAC cooling system failure in high-occupancy zones").
- "confidence": "High", "Medium", or "Low" and a brief reason why.
- "recommended_action": A concrete recommended action for the facility manager.
"""

class GeminiExplainer:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your_gemini_api_key_here":
            self.client = None
            print("WARNING: Valid GEMINI_API_KEY not found in .env. LLM explanations will return fallback text.")
        else:
            self.client = genai.Client(api_key=api_key)

    def explain_anomaly(self, anomaly_context: dict, shap_features: list = None) -> dict:
        """
        Generates a facility-manager friendly explanation for an anomaly using Gemini.
        Returns a structured dictionary.
        """
        if not self.client:
            return {
                "root_cause": "System cannot diagnose without GEMINI_API_KEY.",
                "confidence": "Low",
                "recommended_action": "Add GEMINI_API_KEY to .env file to enable AI diagnostics."
            }
            
        shap_context = "Not available."
        if shap_features:
            shap_context = "\n".join([f"- {f['Feature']} (Importance: {f['Importance']:.2f})" for f in shap_features])
            
        prompt = ANOMALY_PROMPT.format(
            timestamp=anomaly_context.get("timestamp", "Unknown"),
            actual_mw=anomaly_context.get("actual_mw", 0),
            predicted_mw=anomaly_context.get("predicted_mw", 0),
            deviation_pct=anomaly_context.get("deviation_pct", 0),
            lower_bound=anomaly_context.get("lower_bound", 0),
            upper_bound=anomaly_context.get("upper_bound", 0),
            hour=anomaly_context.get("hour", "Unknown"),
            day_of_week=anomaly_context.get("day_of_week", "Unknown"),
            is_weekend=anomaly_context.get("is_weekend", "Unknown"),
            is_holiday=anomaly_context.get("is_holiday", "Unknown"),
            shap_context=shap_context
        )
        
        try:
            response = self.client.models.generate_content(
                model='gemini-1.5-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            
            result = json.loads(response.text)
            return result
            
        except Exception as e:
            err_str = str(e)
            if '429' in err_str or 'RESOURCE_EXHAUSTED' in err_str:
                return {
                    "root_cause": "Anomaly confirmed by ML model. Gemini API quota temporarily exhausted — analysis will resume automatically.",
                    "confidence": "Medium (ML only)",
                    "recommended_action": "Grid deviation detected. Inspect meter data for the flagged timestamp and cross-check with SCADA logs."
                }
            print(f"Gemini API Error: {e}")
            return {
                "root_cause": f"API Error: {err_str}",
                "confidence": "Low",
                "recommended_action": "Check API key and network connection."
            }

if __name__ == "__main__":
    # Test the explainer
    explainer = GeminiExplainer()
    test_context = {
        "timestamp": "2018-07-04 14:00:00",
        "actual_mw": 52000.0,
        "predicted_mw": 41000.0,
        "deviation_pct": 26.8,
        "lower_bound": 38000.0,
        "upper_bound": 44000.0,
        "hour": 14,
        "day_of_week": "Wednesday",
        "is_weekend": "No",
        "is_holiday": "Yes (Independence Day)"
    }
    test_shap = [
        {"Feature": "hour_cos", "Importance": 619.2},
        {"Feature": "lag_1h", "Importance": 4955.4}
    ]
    
    print("Requesting diagnostic from Gemini...")
    diagnostic = explainer.explain_anomaly(test_context, test_shap)
    print(json.dumps(diagnostic, indent=2))
