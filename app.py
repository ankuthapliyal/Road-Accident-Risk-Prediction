from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

# ---------------- PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_custom_weights.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "train_data.csv"

# ---------------- LOAD MODEL ----------------

model = joblib.load(MODEL_PATH)
train_data = pd.read_csv(DATA_PATH)


# ---------------- MODEL FEATURES ----------------

FEATURES = [
    "Accident_Year",
    "Accident_Month",
    "Accident_Hour",
    "Date_Weekday",
    "Accident_Location_A",
    "Accident_Location_A_Chainage_km",
    "Accident_Location_A_Chainage_km_RoadSide",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1",
    "Vehicle_Type_Involved_J_V2"
]

NUMERIC_FEATURES = [
    "Accident_Year",
    "Accident_Location_A_Chainage_km"
]

SEVERITY_LABELS = {
    1: "Fatal Accident",
    2: "Grievous Injury",
    3: "Minor Injury",
    4: "No Injury"
}

SEVERITY_DESCRIPTIONS = {
    1: "Severe outcome predicted by the model",
    2: "Serious injury outcome predicted",
    3: "Minor injury outcome predicted",
    4: "No injury outcome predicted"
}

# ---------------- FORM FIELDS ----------------

FIELD_INFO = [
    {
        "name": "Accident_Year",
        "label": "Accident Year",
        "type": "number",
        "placeholder": "e.g. 2024",
        "icon": "calendar",
        "hint": "Enter the year of the accident"
    },
    {
        "name": "Accident_Month",
        "label": "Accident Month",
        "type": "select",
        "icon": "calendar-days",
        "hint": "Select the accident month"
    },
    {
        "name": "Accident_Hour",
        "label": "Accident Hour",
        "type": "select",
        "icon": "clock",
        "hint": "Select the hour of the accident"
    },
    {
        "name": "Date_Weekday",
        "label": "Day of Week",
        "type": "select",
        "icon": "calendar-check",
        "hint": "Select the day"
    },
    {
        "name": "Accident_Location_A",
        "label": "Accident Location",
        "type": "select",
        "icon": "map-pin",
        "hint": "Select the accident location"
    },
    {
        "name": "Accident_Location_A_Chainage_km",
        "label": "Chainage (KM)",
        "type": "number",
        "placeholder": "Enter chainage",
        "icon": "route",
        "hint": "Enter the road chainage in kilometres"
    },
    {
        "name": "Accident_Location_A_Chainage_km_RoadSide",
        "label": "Road Side",
        "type": "select",
        "icon": "signpost",
        "hint": "Select the roadside"
    },
    {
        "name": "Causes_D",
        "label": "Cause of Accident",
        "type": "select",
        "icon": "alert-triangle",
        "hint": "Select the accident cause"
    },
    {
        "name": "Road_Feature_E",
        "label": "Road Feature",
        "type": "select",
        "icon": "git-branch",
        "hint": "Select the road feature"
    },
    {
        "name": "Road_Condition_F",
        "label": "Road Condition",
        "type": "select",
        "icon": "construction",
        "hint": "Select the road condition"
    },
    {
        "name": "Weather_Conditions_H",
        "label": "Weather Condition",
        "type": "select",
        "icon": "cloud-sun",
        "hint": "Select the weather condition"
    },
    {
        "name": "Vehicle_Type_Involved_J_V1",
        "label": "Vehicle Type 1",
        "type": "select",
        "icon": "car-front",
        "hint": "Select the first vehicle type"
    },
    {
        "name": "Vehicle_Type_Involved_J_V2",
        "label": "Vehicle Type 2",
        "type": "select",
        "icon": "truck",
        "hint": "Select the second vehicle type"
    }
]


# ---------------- DISPLAY LABEL MAPPINGS ----------------

DISPLAY_MAPS = {
    "Accident_Month": {
        "1": "January", "2": "February", "3": "March",
        "4": "April", "5": "May", "6": "June",
        "7": "July", "8": "August", "9": "September",
        "10": "October", "11": "November", "12": "December"
    },

    "Date_Weekday": {
        "1": "Monday", "2": "Tuesday", "3": "Wednesday",
        "4": "Thursday", "5": "Friday", "6": "Saturday",
        "7": "Sunday"
    },

    "Accident_Location_A": {
        "1": "Urban Area",
        "2": "Rural Area",
        "3": "Unallocated"
    },

    "Causes_D": {
        "1": "Overturning",
        "2": "Head-on Collision",
        "3": "Rear-end Collision",
        "4": "Brush / Side Swipe Collision",
        "5": "Right-turn Collision",
        "6": "Skidding",
        "8": "Overtaking"
    },

    "Road_Feature_E": {
        "1": "Single Lane",
        "2": "Two Lanes",
        "3": "Three or More Lanes (No Divider)",
        "4": "Four or More Lanes (With Divider)"
    },

    "Road_Condition_F": {
        "1": "Straight Road",
        "2": "Slight Curve",
        "3": "Sharp Curve",
        "4": "Flat Road",
        "5": "Gentle Incline",
        "6": "Steep Incline",
        "7": "Hump",
        "8": "Dip"
    },

    "Weather_Conditions_H": {
        "1": "Fine Weather",
        "2": "Mist / Fog",
        "3": "Cloudy",
        "4": "Light Rain",
        "5": "Heavy Rain",
        "6": "Hail / Sleet",
        "7": "Snow",
        "8": "Strong Wind",
        "9": "Dust Storm",
        "10": "Very Hot",
        "11": "Very Cold",
        "12": "Other Weather Conditions"
    },

    "Vehicle_Type_Involved_J_V1": {
        "1": "Car / Jeep / Van",
        "2": "SUV",
        "3": "Bus",
        "4": "Mini Bus",
        "5": "Truck",
        "6": "Two Wheeler",
        "7": "Three Wheeler",
        "8": "Bicycle",
        "9": "Pedestrian",
        "10": "Tractor",
        "11": "Unknown",
        "12": "Animal",
        "13": "Objects",
        "14": "LCV",
        "15": "MAV"
    },

    "Vehicle_Type_Involved_J_V2": {
        "1": "Car / Jeep / Van",
        "2": "SUV",
        "3": "Bus",
        "4": "Mini Bus",
        "5": "Truck",
        "6": "Two Wheeler",
        "7": "Three Wheeler",
        "8": "Bicycle",
        "9": "Pedestrian",
        "10": "Tractor",
        "11": "Unknown",
        "12": "Animal",
        "13": "Objects",
        "14": "LCV",
        "15": "MAV",
        "Unknown": "Not Recorded"
    },

    "Accident_Location_A_Chainage_km_RoadSide": {
        "1": "Roadside Category 1",
        "2": "Roadside Category 2"
    }
}



# ---------------- DROPDOWN OPTIONS ----------------

for field in FIELD_INFO:

    column = field["name"]

    if field["type"] == "select":

        values = (
            train_data[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        # Sort Accident Hour numerically
        if column == "Accident_Hour":
            values = sorted(values, key=lambda x: float(x))
        else:
            values = sorted(values)

        field["options"] = []

        for value in values:

            label = DISPLAY_MAPS.get(column, {}).get(
                value, f"Category {value}"
            )

            # Convert hour into readable time
            if column == "Accident_Hour":
                hour = int(float(value))
                label = f"{hour:02d}:00"

            field["options"].append({
                "value": value,
                "label": label
            })



# ---------------- HOME ROUTE ----------------

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probabilities = None
    error = None
    form_values = {}

    if request.method == "POST":

        try:
            input_values = {}

            # Collect form data
            for field in FIELD_INFO:

                column = field["name"]
                value = request.form.get(column, "").strip()

                form_values[column] = value

                if value == "":
                    raise ValueError(
                        f"Please fill the {field['label']} field."
                    )

                if column in NUMERIC_FEATURES:
                    input_values[column] = float(value)
                else:
                    input_values[column] = value

            # Create model input with exact feature order
            input_df = pd.DataFrame(
                [input_values],
                columns=FEATURES
            )

            # Match categorical data types used in training
            for column in FEATURES:
                if column not in NUMERIC_FEATURES:
                    input_df[column] = input_df[column].astype("string")

            # Predict severity
            predicted_class = int(model.predict(input_df)[0])

            prediction = {
                "class": predicted_class,
                "label": SEVERITY_LABELS.get(
                    predicted_class, "Unknown"
                ),
                "description": SEVERITY_DESCRIPTIONS.get(
                    predicted_class, ""
                )
            }

            # Get model probability scores
            if hasattr(model, "predict_proba"):

                scores = model.predict_proba(input_df)[0]

                probabilities = []

                for class_value, score in zip(model.classes_, scores):

                    class_id = int(class_value)

                    probabilities.append({
                        "label": SEVERITY_LABELS.get(
                            class_id, "Unknown"
                        ),
                        "value": round(float(score) * 100, 2),
                        "class": class_id
                    })

                probabilities.sort(
                    key=lambda item: item["value"],
                    reverse=True
                )

        except ValueError as e:
            error = str(e)

        except Exception as e:
            error = f"Prediction error: {str(e)}"


    return render_template(
        "index.html",
        fields=FIELD_INFO,
        prediction=prediction,
        probabilities=probabilities,
        error=error,
        form_values=form_values
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(debug=True)