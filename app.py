import csv
import io
import os
import numpy as np
from flask import Flask, jsonify, render_template, request, Response

BASE_APP_DIR = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(BASE_APP_DIR, "templates") if os.path.isdir(os.path.join(BASE_APP_DIR, "templates")) else BASE_APP_DIR
app = Flask(__name__, template_folder=TPL_DIR)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "iot-bigdata-pipeline"})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    data = request.get_json(force=True) or {}
    scenario = data.get("scenario", "accident")
    n_sensors = max(500, min(int(data.get("sensors", 10000)), 25000))
    temp_limit = float(data.get("temp_limit", 85.0))
    press_limit = float(data.get("pressure_limit", 6.5))
    z_limit = float(data.get("z_limit", 3.0))

    rng = np.random.default_rng(42 if scenario != "normal" else 7)
    temps = rng.normal(62.0, 7.5, n_sensors)
    press = rng.normal(4.2, 0.65, n_sensors)

    if scenario == "normal":
        n_anom = 0
    else:
        n_anom = max(8, int(n_sensors * (0.025 if scenario == "accident" else 0.015)))
        anom_idx = rng.choice(n_sensors, size=n_anom, replace=False)
        temps[anom_idx] += rng.uniform(25.0, 42.0, n_anom)
        press[anom_idx] += rng.uniform(2.0, 3.6, n_anom)

    z_temp = np.abs((temps - np.mean(temps)) / max(1e-6, np.std(temps)))
    is_anom = (temps > temp_limit) | (press > press_limit) | (z_temp > z_limit)
    anom_count = int(np.sum(is_anom))
    anom_pct = round(anom_count / n_sensors * 100.0, 2)

    csv_mb = round(n_sensors * 10 * 0.000124, 2)
    parquet_mb = round(csv_mb * 0.11, 2)
    savings_pct = round((1.0 - parquet_mb / max(0.01, csv_mb)) * 100.0, 1)

    hist_counts, edges = np.histogram(temps, bins=26)
    hist_x = [round(float((edges[i] + edges[i + 1]) / 2.0), 1) for i in range(len(hist_counts))]

    top_anomalies = []
    worst_msg = "Bütün sensorlar normal diapazondadır."
    anom_indices = np.where(is_anom)[0]
    if len(anom_indices) > 0:
        worst_i = int(anom_indices[np.argmax(temps[anom_indices])])
        worst_msg = f"Ən kritik sensor: SNS-{worst_i + 1001:05d} ({temps[worst_i]:.1f}°C, {press[worst_i]:.1f} bar)"
        for idx in anom_indices[:8]:
            top_anomalies.append({
                "sensor_id": f"SNS-{idx + 1001:05d}",
                "temp": round(float(temps[idx]), 2),
                "pressure": round(float(press[idx]), 2),
                "z_score": round(float(z_temp[idx]), 2),
            })

    story_steps = [
        f"1. Qəbul: {n_sensors:,} virtual sənaye sensorundan {n_sensors * 10:,} sətir axın məlumatı oxundu.",
        f"2. Filtr: Z-Score (>{z_limit}) və hədd yoxlaması ({temp_limit}°C / {press_limit} bar) tətbiq edildi.",
        f"3. Diaqnoz: {anom_count} anomaliya ({anom_pct}%) aşkarlandı. {worst_msg}",
        f"4. Saxlama: Məlumat CSV ({csv_mb} MB) əvəzinə Parquet ({parquet_mb} MB) kimi sıxıldı — {savings_pct}% qənaət!",
    ]

    return jsonify({
        "sensors": n_sensors,
        "total_rows": n_sensors * 10,
        "anom_count": anom_count,
        "anom_pct": anom_pct,
        "csv_mb": csv_mb,
        "parquet_mb": parquet_mb,
        "savings_pct": savings_pct,
        "hist_x": hist_x,
        "hist_y": hist_counts.tolist(),
        "temp_limit": temp_limit,
        "top_anomalies": top_anomalies,
        "story_steps": story_steps,
        "has_alert": anom_count > 0,
    })


@app.route("/api/export.csv", methods=["POST"])
def api_export():
    data = request.get_json(force=True) or {}
    n_sensors = max(500, min(int(data.get("sensors", 10000)), 25000))
    temp_limit = float(data.get("temp_limit", 85.0))
    rng = np.random.default_rng(42)
    temps = rng.normal(62.0, 8.5, n_sensors)
    press = rng.normal(4.2, 0.75, n_sensors)

    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Sensor_ID", "Temperatur_C", "Tezyiq_Bar", "Status"])
    for i in range(min(300, n_sensors)):
        st = "ANOMALIYA" if temps[i] > temp_limit else "NORMAL"
        w.writerow([f"SNS-{i + 1001:05d}", round(float(temps[i]), 2), round(float(press[i]), 2), st])
    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=iot_sensor_hesabat.csv"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
