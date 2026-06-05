def get_aqi_category(aqi):
    aqi = float(aqi)
    if aqi <= 50:
        return "Good",      "#00e400", "Air quality is satisfactory."
    elif aqi <= 100:
        return "Moderate",  "#ffff00", "Acceptable; some pollutants may affect sensitive groups."
    elif aqi <= 200:
        return "Poor",      "#ff7e00", "Sensitive groups may experience health effects."
    elif aqi <= 300:
        return "Very Poor", "#ff0000", "Everyone may experience health effects; limit outdoor activity."
    else:
        return "Severe",    "#8b0000", "Emergency conditions; avoid outdoor activity."