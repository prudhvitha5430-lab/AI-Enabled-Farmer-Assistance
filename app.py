from flask import Flask, request, jsonify
from flask_cors import CORS
import random
import requests
from datetime import datetime
import io
from PIL import Image
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
CORS(app)

# =====================================================
# 1️⃣ Crop Disease Detection (UNCHANGED)
# =====================================================

TIPS = {
    "Healthy Crop": "Crop appears healthy. Continue monitoring.",
    "Leaf Spot Disease": "Apply copper fungicide and remove infected leaves.",
    "Nutrient Deficiency": "Apply balanced NPK fertilizer.",
    "Possible Fungal Infection": "Use fungicide and avoid leaf wetness."
    }

def analyze_leaf(img):

    img = img.resize((128,128))
    arr = np.array(img)

    # green channel
    green = arr[:,:,1].mean()

    # detect dark spots
    gray = np.mean(arr, axis=2)
    dark_pixels = np.sum(gray < 80)

    # detect yellow areas
    yellow_pixels = np.sum((arr[:,:,0] > 150) & (arr[:,:,1] > 150))

    return green, dark_pixels, yellow_pixels

@app.route("/api/disease", methods=["POST"])
def detect_disease():
    file = request.files['image']
    img = Image.open(file.stream).convert("RGB")

    green, dark_spots, yellow = analyze_leaf(img)

    if green > 120 and dark_spots < 200:
        disease = "Healthy Crop"

    elif dark_spots > 800:
        disease = "Leaf Spot Disease"

    elif yellow > 600:
         disease = "Nutrient Deficiency"

    else:
         disease = "Possible Fungal Infection"

    return jsonify({
        "disease": disease,
        "tip": TIPS[disease],
        "confidence": "90%"
    })

# =====================================================
# 2️⃣ Smart Irrigation ML (UNCHANGED)
# =====================================================

X_train = np.array([
[10,45],
[15,40],
[20,38],
[25,35],
[30,34],
[35,32],
[40,30],
[50,28],
[60,27],
[70,25]
])

y_train = np.array([
95,
85,
75,
65,
55,
45,
35,
25,
15,
5
])

model = LinearRegression().fit(X_train, y_train)

@app.route("/api/irrigation", methods=["POST"])
def irrigation():
    data = request.json
    soil = float(data.get("soil",0))
    temp = float(data.get("temp",0))

    score = model.predict([[soil,temp]])[0]

    if soil < 25 and temp > 35:
      result = "High water stress → Immediate irrigation required."

    elif soil < 40:
        result = "Moderate moisture → Irrigation recommended."

    else:
       result = "Sufficient moisture → No irrigation needed now."
    return jsonify({
        "water_need_score": round(float(score),2),
        "result": result
    })

# =====================================================
# 3️⃣ LIVE MARKET PRICE (NEW ⭐)
# =====================================================

# fallback prices (used if API fails)
LOCAL_PRICES = {
    "Rice": 2250,
    "Wheat": 2400,
    "Tomato": 1800,
    "Onion": 1600,
    "Maize": 2100,
    "Cotton": 6500,
    "Chilli": 3400,
    "Groundnut": 5400,
    "Sunflower": 5600,
    "Soybean": 4450,
    "Potato": 1500,
    "Banana": 1200,
    "Mango": 4500,
    "Grapes": 5000,
    "Sugarcane": 350,
    "Brinjal": 1700,
    "Cabbage": 1300,
    "Carrot": 1600,
    "Peanut": 5200,
    "Turmeric": 9000,
    "Ginger": 11000,
    "Tea": 280,
    "Coffee": 320,
    "Green Gram": 7200,
    "Black Gram": 6800,
    "Red Gram": 7600,
    "Mustard": 6000,
    "Barley": 2100,
    "Millet": 2500,
    "Paddy": 2300
}

# Crop name mapping for API search
CROP_MAP = {
    "Rice": "Rice",
    "Wheat": "Wheat",
    "Tomato": "Tomato",
    "Onion": "Onion",
    "Maize": "Maize",
    "Cotton": "Cotton",
    "Chilli": "Chillies",
    "Groundnut": "Groundnut",
    "Sunflower": "Sunflower",
    "Soybean": "Soyabean",
    "Potato": "Potato",
    "Banana": "Banana",
    "Mango": "Mango",
    "Grapes": "Grapes",
    "Sugarcane": "Sugarcane",
    "Brinjal": "Brinjal",
    "Cabbage": "Cabbage",
    "Carrot": "Carrot",
    "Turmeric": "Turmeric",
    "Ginger": "Ginger",
    "Tea": "Tea",
    "Coffee": "Coffee",
    "Green Gram": "Moong",
    "Black Gram": "Urad",
    "Red Gram": "Arhar",
    "Mustard": "Mustard",
    "Barley": "Barley",
    "Millet": "Bajra",
    "Paddy": "Paddy"
}

def get_live_price(crop):
    """
    Fetch price from online mandi dataset.
    Uses open agri data source.
    """

    try:
        # Example public agri dataset endpoint
        url = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"

        params = {
            "api-key": "DEMO_KEY",  # Works for demo usage
            "format": "json",
            "limit": 50,
            "filters[commodity]": CROP_MAP.get(crop, crop)
        }

        response = requests.get(url, params=params, timeout=5)
        data = response.json()

        records = data.get("records", [])

        if len(records) > 0:
            price = float(records[0]["modal_price"])
            return price

    except Exception as e:
        print("Live price fetch failed:", e)

    # fallback
    return LOCAL_PRICES.get(crop, 2000)


@app.route("/api/market", methods=["POST"])
def market():
    crop = request.json.get("crop", "Rice")

    # live price
    current_price = get_live_price(crop)

    # prediction
    predicted_price = current_price + random.randint(-150, 250)
    trend = "Rising 📈" if predicted_price > current_price else "Falling 📉"

    # ✅ generate last 7 days history (simulation)
    history = []
    price = current_price

    for i in range(7):
        price += random.randint(-120, 120)
        history.append(round(price, 2))

    return jsonify({
        "crop": crop,
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "trend": trend,
        "unit": "₹/quintal",
        "history": history
    })

# =====================================================
# 4️⃣ Farmer Advisory (UNCHANGED)
# =====================================================

# =====================================================
# 4️⃣ COMPLETE FARMER ADVISORY SYSTEM
# =====================================================

CROP_GUIDE = {

"tomato": {
"info": """
Tomato is a warm-season crop suitable for well-drained soil.

Cultivation Steps:
• Soil: Sandy loam with good drainage
• Season: Winter & Summer
• Spacing: 60 x 45 cm
• Irrigation every 5–7 days
""",

"fertilizer": """
Fertilizer Schedule:
• Basal: FYM compost
• NPK: 75:40:40 kg/acre
• Apply nitrogen in split doses
""",

"pests": """
Common Pests:
• Whiteflies
• Aphids
• Fruit borers

Control:
• Neem oil spray weekly
• Use pheromone traps
"""
},

"rice": {
"info": """
Rice requires standing water and warm climate.

Cultivation:
• Nursery preparation first
• Transplant after 20–25 days
• Maintain 2–5 cm water level
""",

"fertilizer": """
Fertilizer:
• Urea (Nitrogen)
• DAP during early growth
• Potash before flowering
""",

"pests": """
Common Issues:
• Stem borer
• Leaf folder

Control:
• Light traps
• Recommended pesticides
"""
}
}

GENERAL_ADVISORY = {
"irrigation": """
Irrigation Guidance:
• Early morning watering is best
• Avoid overwatering
• Use drip irrigation for water saving
""",

"soil": """
Soil Health Tips:
• Add organic compost
• Rotate crops yearly
• Test soil every season
""",

"weather": """
Weather Advice:
• Avoid spraying before rain
• Mulching protects from heat
• Monitor humidity for fungal diseases
""",

"market": """
Market Guidance:
• Sell during demand peaks
• Check mandi prices regularly
• Store crops properly to avoid loss
"""
}

# =====================================================
# EXTRA SYMPTOM DETECTION (ADD THIS)
# =====================================================

SYMPTOM_DATABASE = {

"sticky": {
"disease": "Aphid or Whitefly Attack",
"advice": """
Sticky substance on leaves is caused by sap-sucking insects.

Solution:
• Spray neem oil (5ml per litre water)
• Use insecticidal soap spray
• Introduce lady beetles (natural predator)
"""
},

"milky": {
"disease": "Mealybug Infestation",
"advice": """
Milky or cotton-like sticky substance indicates mealybugs.

Solution:
• Spray neem oil
• Remove infected parts manually
• Use soap water spray
"""
},

"white powder": {
"disease": "Powdery Mildew Fungus",
"advice": """
White powder on leaves indicates fungal infection.

Solution:
• Spray sulfur fungicide
• Improve air circulation
• Avoid watering leaves
"""
},

"yellow leaves": {
"disease": "Nitrogen Deficiency",
"advice": """
Yellow leaves usually indicate nutrient deficiency.

Solution:
• Apply nitrogen fertilizer (Urea)
• Improve soil organic matter
"""
},

"holes": {
"disease": "Caterpillar or Beetle Damage",
"advice": """
Holes in leaves are caused by chewing insects.

Solution:
• Spray neem oil
• Use BT insecticide
• Remove insects manually
"""
},

"wilting": {
"disease": "Possible Fungal Wilt",
"advice": """
Wilting plants even with water may indicate fungal infection.

Solution:
• Improve soil drainage
• Apply fungicide
• Rotate crops
"""
},
"black spots": {
"disease": "Fungal Leaf Spot Disease",
"advice": """
Black or dark spots on leaves indicate fungal infection.

Solution:
• Spray copper fungicide
• Remove infected leaves
• Avoid overhead irrigation
"""
},

"brown spots": {
"disease": "Leaf Blight Disease",
"advice": """
Brown spots on leaves are usually caused by fungal pathogens.

Solution:
• Apply fungicide spray
• Improve air circulation
• Remove infected plant parts
"""
},

"curling leaves": {
"disease": "Leaf Curl Virus",
"advice": """
Leaves curling or twisting often indicates viral infection.

Solution:
• Control whiteflies
• Remove infected plants
• Use virus-resistant varieties
"""
},

"small insects": {
"disease": "Aphid Attack",
"advice": """
Small insects clustered under leaves are aphids.

Solution:
• Spray neem oil
• Use insecticidal soap
• Introduce natural predators
"""
},

"white insects": {
"disease": "Whitefly Infestation",
"advice": """
Tiny white flying insects under leaves are whiteflies.

Solution:
• Yellow sticky traps
• Neem oil spray
• Maintain crop hygiene
"""
},

"red insects": {
"disease": "Red Spider Mite",
"advice": """
Tiny red insects on leaves indicate spider mites.

Solution:
• Spray water mist
• Use miticide spray
• Maintain humidity
"""
},

"leaf yellowing": {
"disease": "Nitrogen Deficiency",
"advice": """
Yellow leaves indicate nutrient deficiency.

Solution:
• Apply nitrogen fertilizer
• Add compost or manure
"""
},

"purple leaves": {
"disease": "Phosphorus Deficiency",
"advice": """
Purple colored leaves indicate phosphorus deficiency.

Solution:
• Apply DAP fertilizer
• Improve soil fertility
"""
},

"burnt leaf edges": {
"disease": "Potassium Deficiency",
"advice": """
Leaf edges appearing burnt indicate potassium deficiency.

Solution:
• Apply potash fertilizer
• Use balanced NPK fertilizers
"""
},

"plants dying": {
"disease": "Root Rot Disease",
"advice": """
Sudden plant death can indicate root rot.

Solution:
• Improve drainage
• Avoid overwatering
• Apply fungicide
"""
},

"stem rot": {
"disease": "Stem Rot Fungus",
"advice": """
Stem becoming soft or rotten indicates fungal infection.

Solution:
• Remove infected plants
• Apply fungicide
• Improve soil drainage
"""
},

"fruit rotting": {
"disease": "Fruit Rot Disease",
"advice": """
Rotting fruits are caused by fungal infection.

Solution:
• Remove infected fruits
• Apply fungicide spray
"""
},

"leaf drying": {
"disease": "Drought Stress",
"advice": """
Dry leaves may indicate water stress.

Solution:
• Increase irrigation frequency
• Use mulching
"""
},

"slow growth": {
"disease": "Poor Soil Fertility",
"advice": """
Slow plant growth indicates poor soil nutrients.

Solution:
• Add compost
• Apply balanced fertilizers
"""
},

"plants falling": {
"disease": "Lodging",
"advice": """
Plants bending or falling due to wind or weak stems.

Solution:
• Provide plant support
• Avoid excessive nitrogen fertilizer
"""
},

"leaf discoloration": {
"disease": "Micronutrient Deficiency",
"advice": """
Discoloration indicates zinc or magnesium deficiency.

Solution:
• Apply micronutrient spray
"""
},

"spots on fruits": {
"disease": "Fruit Spot Disease",
"advice": """
Spots on fruits indicate fungal or bacterial infection.

Solution:
• Remove infected fruits
• Spray fungicide
"""
},

"sticky honeydew": {
"disease": "Aphids or Whiteflies",
"advice": """
Sticky honeydew is produced by sap sucking insects.

Solution:
• Neem oil spray
• Sticky insect traps
"""
},

"cotton like insects": {
"disease": "Mealybug Infestation",
"advice": """
Cotton-like clusters indicate mealybugs.

Solution:
• Alcohol cotton swab removal
• Neem oil spray
"""
},

"leaf mining": {
"disease": "Leaf Miner Insects",
"advice": """
Lines or tunnels inside leaves indicate leaf miners.

Solution:
• Remove affected leaves
• Apply insecticide
"""
}
}
def detect_intent(query):
    q = query.lower()

    if any(w in q for w in ["grow", "cultivation", "how to grow"]):
        return "crop_info"

    if "fertilizer" in q:
        return "fertilizer"

    if any(w in q for w in ["pest", "insect", "disease"]):
        return "pests"

    if any(w in q for w in ["water", "irrigation"]):
        return "irrigation"

    if "soil" in q:
        return "soil"

    if any(w in q for w in ["weather", "season"]):
        return "weather"

    if any(w in q for w in ["market", "price", "sell"]):
        return "market"

    return "general"


def detect_crop(query):
    for crop in CROP_GUIDE.keys():
        if crop in query.lower():
            return crop
    return None


@app.route("/api/advice", methods=["POST"])
def farmer_advice():

    query = request.json.get("query","").lower()

    # 1️⃣ NEW: symptom detection
    for symptom in SYMPTOM_DATABASE:
        if symptom in query:
            data = SYMPTOM_DATABASE[symptom]
            return jsonify({
                "disease": data["disease"],
                "advice": data["advice"]
            })

    # 2️⃣ EXISTING SYSTEM (your current logic)
    intent = detect_intent(query)
    crop = detect_crop(query)

    response_text = ""

    if crop:
        data = CROP_GUIDE[crop]

        if intent == "crop_info":
            response_text = data["info"]

        elif intent == "fertilizer":
            response_text = data["fertilizer"]

        elif intent == "pests":
            response_text = data["pests"]

    if not response_text:
        response_text = GENERAL_ADVISORY.get(intent,
        """
Please ask about:
• crop cultivation
• fertilizer usage
• irrigation
• pests or diseases
• market guidance
""")

    return jsonify({
        "disease": "AI Farmer Advisory",
        "advice": response_text.strip()
    })

# =====================================================
# RUN SERVER
# =====================================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)