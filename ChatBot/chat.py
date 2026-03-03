"""Chat engine: load trained model, predict intent, generate response.

Usage from dashboard.py:
    from ChatBot.chat import ChatEngine
    chat_engine = ChatEngine()
    response = chat_engine.get_response(user_message, system_data)
"""

import os

import torch
import torch.nn.functional as F

from ChatBot.nlp_utils import tokenize, bag_of_words
from ChatBot.model import IntentClassifier

MODEL_PATH = os.path.join(os.path.dirname(__file__), "chatbot_model.pth")
CONFIDENCE_THRESHOLD = 0.60


class ChatEngine:
    """Loads trained intent classifier and generates responses."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.all_words = None
        self.tags = None
        self._load_model()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            print(f"ChatBot: No trained model at {MODEL_PATH}. Chat disabled.")
            return

        checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        self.all_words = checkpoint["all_words"]
        self.tags = checkpoint["tags"]

        self.model = IntentClassifier(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_classes=checkpoint["num_classes"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        print(
            f"ChatBot: Loaded model with {len(self.tags)} intents, "
            f"{len(self.all_words)} vocab words."
        )

    def predict_intent(self, message):
        """Predict intent tag and confidence from user message."""
        if self.model is None:
            return None, 0.0

        tokens = tokenize(message)
        bow = bag_of_words(tokens, self.all_words)
        bow_tensor = torch.FloatTensor(bow).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(bow_tensor)
            probs = F.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, dim=1)

        tag = self.tags[predicted.item()]
        return tag, confidence.item()

    def get_response(self, message, system_data):
        """Process user message and return response dict.

        Args:
            message: user's text input
            system_data: dict with current system values (built by dashboard)

        Returns:
            dict with keys: response, intent, confidence
        """
        tag, confidence = self.predict_intent(message)

        if tag is None:
            return {
                "response": "Chat is not available. The chatbot model has not been trained yet.",
                "intent": None,
                "confidence": 0.0,
            }

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "response": (
                    "I'm not sure I understand. Try asking about: "
                    "export, import, battery, PV, load, SOC, profit, "
                    "mode, prices, or export limit."
                ),
                "intent": tag,
                "confidence": round(confidence, 3),
            }

        response_text = self._build_response(tag, system_data)
        return {
            "response": response_text,
            "intent": tag,
            "confidence": round(confidence, 3),
        }

    def _build_response(self, tag, d):
        """Map intent tag to natural language response using live system data."""

        if tag == "greeting":
            return (
                "Hello! I'm the EMSAI assistant. Ask me about the system's "
                "current state — export, import, battery, PV, load, profit, and more."
            )

        if tag == "help":
            return (
                "I can answer questions about:\n"
                "- Grid export/import power\n"
                "- PV solar output\n"
                "- Battery power and SOC\n"
                "- Load consumption\n"
                "- Cumulative profit, battery wear, net profit\n"
                "- Current mode, export limit, and prices\n"
                "- Simulation time/step"
            )

        if tag == "export":
            export_kw = d.get("export_kw", 0)
            if export_kw >= 0:
                return f"Current grid export is {export_kw:.1f} kW."
            return (
                f"The system is not exporting. It is importing "
                f"{abs(export_kw):.1f} kW from the grid."
            )

        if tag == "import":
            export_kw = d.get("export_kw", 0)
            if export_kw < 0:
                return f"Currently importing {abs(export_kw):.1f} kW from the grid."
            return (
                f"The system is not importing. It is exporting "
                f"{export_kw:.1f} kW to the grid."
            )

        if tag == "grid":
            export_kw = d.get("export_kw", 0)
            if export_kw >= 0:
                return f"Grid power is {export_kw:.1f} kW (exporting to grid)."
            return f"Grid power is {export_kw:.1f} kW (importing from grid)."

        if tag == "soc":
            soc = d.get("soc", 0)
            return f"Battery state of charge is {soc:.1f}%."

        if tag == "battery_power":
            batt = d.get("battery_kw", 0)
            if batt > 0.1:
                return f"Battery is charging at {batt:.1f} kW."
            if batt < -0.1:
                return f"Battery is discharging at {abs(batt):.1f} kW."
            return "Battery is idle (0.0 kW)."

        if tag == "pv":
            pv = d.get("pv_kw", 0)
            return f"PV solar output is {pv:.1f} kW."

        if tag == "load":
            load = d.get("load_kw", 0)
            return f"Current load consumption is {load:.1f} kW."

        if tag == "profit":
            profit = d.get("cumulative_profit", 0)
            return f"Cumulative grid profit is {profit:.2f} shekel."

        if tag == "battery_cost":
            cost = d.get("cumulative_battery_cost", 0)
            return f"Cumulative battery wear cost is {cost:.2f} shekel."

        if tag == "net_profit":
            net = d.get("net_profit", 0)
            return f"Net profit (grid revenue minus battery wear) is {net:.2f} shekel."

        if tag == "mode":
            mode = d.get("control_mode", "manual")
            mode_names = {
                "manual": "Manual",
                "ai": "AI (DDPG)",
                "algorithm": "Algorithm (rule-based)",
            }
            return f"System is currently in {mode_names.get(mode, mode)} mode."

        if tag == "export_limit":
            limit = d.get("export_limit", 0)
            return f"Grid export limit is set to {limit:.1f} kW."

        if tag == "prices":
            ep = d.get("export_price", 0)
            ip = d.get("import_price", 0)
            cc = d.get("cycling_cost", 0)
            return (
                f"Export price: {ep:.2f} shekel/kWh\n"
                f"Import price: {ip:.2f} shekel/kWh\n"
                f"Battery cycling cost: {cc:.4f} shekel/kWh"
            )

        if tag == "hour":
            step = d.get("step_count", 0)
            hour = (step % 96) * 0.25
            h = int(hour)
            m = int((hour % 1) * 60)
            return f"Current simulation time: {h:02d}:{m:02d} (step {step})."

        return (
            "I don't have information about that. "
            "Try asking about export, import, battery, PV, load, or profit."
        )
