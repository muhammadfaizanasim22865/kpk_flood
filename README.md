# 🌊 KPK Flood Susceptibility

> Pick any point in Khyber Pakhtunkhwa and find out how flood-prone that land historically is — using satellite data and machine learning.

Khyber Pakhtunkhwa faces destructive floods again and again, and the damage is worst where people build without knowing how the land behaves when water comes. This project answers a simple question for any location in the province: **based on the terrain and environment, how susceptible is this place to flooding?**

## 🔍 What It Does

1. **You choose a location** — click a point on the map or enter coordinates anywhere in Khyber Pakhtunkhwa.
2. **Satellite data is pulled for that exact point** from Google Earth Engine — elevation, slope, vegetation, rainfall history, distance to rivers and drainage, and more.
3. **A trained XGBoost model reads those signals** the same way it learned from historical data.
4. **You get a susceptibility score and a risk level** — Low, Moderate, High, or Very High — with the underlying terrain values shown, so the result is explainable, not a black box.

> ⚠️ This reflects **historical flood susceptibility** — how prone an area is based on its land and environment. It is **not a flood forecast** and does not predict that a flood will happen.

## 🧠 What the Model Looks At

Nine geospatial signals are extracted for every point, from real satellite and terrain datasets:

| Signal | What it tells us | Source |
|---|---|---|
| Elevation, slope, aspect, curvature | How water would flow across this land | FABDEM |
| Topographic Wetness Index | Where water naturally collects | Derived from elevation |
| Distance to drainage | How close the nearest drainage path is | MERIT Hydro |
| Distance to rivers | How close the nearest river is | JRC Global Surface Water |
| Vegetation (NDVI) | How much plant cover protects the soil | Landsat 8 (2021–2023) |
| Rainfall frequency | How often heavy rain hits this area | CHIRPS (2010–2023) |

These are transformed into the 11 engineered features the XGBoost model was trained on.

## 📍 Example

Coordinates near Peshawar (`34.0152, 71.5252`) return a **Very High** susceptibility score — low elevation, gentle slope, high historical rainfall frequency. The response includes every terrain value behind the score, plus a plain-language disclaimer, so anyone can see *why* the model judged the land that way.

## 🛠️ Tech Stack

- **Machine Learning:** XGBoost, scikit-learn
- **Geospatial Data:** Google Earth Engine (FABDEM, MERIT Hydro, JRC, Landsat 8, CHIRPS)
- **Backend:** Python, FastAPI
- **Frontend:** Interactive map (Leaflet)

## ⚖️ Honest Limitations

- The score is a **relative susceptibility index**, not a calibrated probability and not a forecast.
- Risk-level thresholds are indicative and have not been independently validated against real flood outcomes.
- Results depend on satellite dataset coverage; points at dataset edges or under persistent cloud cover may return incomplete data.

## 👨‍💻 Author

**Muhammad Faizan Asim** — Building Agentic AI Systems & ML Products
[LinkedIn](https://www.linkedin.com/in/muhammadfaizanasim) · [Portfolio](https://muhammadfaizanasim.qzz.io)

## 📄 License

MIT — see [LICENSE](LICENSE).
