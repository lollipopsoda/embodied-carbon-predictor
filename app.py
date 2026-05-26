from flask import Flask, request, render_template, jsonify, send_file
import pandas as pd
import pickle
from catboost import CatBoostRegressor
from collections import deque
import json
import io
import itertools
import numpy as np
from datetime import datetime

app = Flask(__name__)

# 加载模型
with open('catboost_best.pkl', 'rb') as f:
    model = pickle.load(f)

feature_names = [
    'Economic level',
    'Provincial grid emission factor (kg CO₂e/kwh)',
    'Climate type',
    'Green label',
    'Building height (m)',
    'Number of basement floors',
    'Total building area (㎡)',
    'Main building material type',
    'Prefabrication rate'
]

mappings = {
    'Economic level': {
        'First-tier cities': 0,
        'New first-tier cities': 1,
        'Second-tier cities': 2,
        'Third-tier and below cities': 3
    },
    'Climate type': {
        'Cold': 0,
        'Hot-Summer and Cold-Winter': 1,
        'Hot-Summer and Warm-Winter': 2,
        'Severe Cold': 3
    },
    'Green label': {'No': 0, 'Yes': 1},
    'Main building material type': {
        'Brick': 0,
        'Concrete block': 1,
        'Reinforced concrete': 2,
        'Steel': 3
    },
    'Prefabrication rate': {'No': 0, '≥50%': 1, '＜50%': 2}
}

# ------------------------------------------------------------
# 加载城市数据
# ------------------------------------------------------------
def load_city_data():
    city_df = pd.read_excel('city.xlsx', sheet_name='Sheet1')
    city_df.columns = ['Province', 'City']
    climate_df = pd.read_excel('climate.xlsx', sheet_name='Sheet1')
    climate_df.columns = ['Province', 'City', 'Climate type']
    economy_df = pd.read_excel('economy.xlsx', sheet_name='Sheet1')
    economy_df.columns = ['Province', 'City', 'Economic level']
    emission_df = pd.read_excel('grid_emission.xlsx', sheet_name='Sheet1')
    emission_df.columns = ['Province', 'Provincial grid emission factor (kg CO₂e/kwh)']

    merged = city_df.merge(climate_df, on=['Province', 'City'], how='inner')
    merged = merged.merge(economy_df, on=['Province', 'City'], how='inner')
    merged = merged.merge(emission_df, on='Province', how='left')

    merged = merged[~merged['Province'].str.contains('西藏|Tibet', na=False)]
    merged = merged[merged['Climate type'] != 'Mild']
    merged = merged[merged['Provincial grid emission factor (kg CO₂e/kwh)'].notna()]

    cities = []
    for _, row in merged.iterrows():
        cities.append({
            'city': row['City'],
            'province': row['Province'],
            'economic_level': row['Economic level'],
            'emission_factor': float(row['Provincial grid emission factor (kg CO₂e/kwh)']),
            'climate_type': row['Climate type']
        })
    return cities

CITY_DATA = load_city_data()
print(f"Loaded {len(CITY_DATA)} cities.")

# 创建城市快速查找字典
city_lookup = {}
for c in CITY_DATA:
    city_lookup[(c['province'], c['city'])] = c

history = deque(maxlen=100)

# ------------------------------------------------------------
# API 路由
# ------------------------------------------------------------
@app.route('/api/cities')
def get_cities():
    return jsonify({'cities': CITY_DATA})

@app.route('/api/history')
def get_history():
    return jsonify({'history': list(history)})

@app.route('/api/history_detail/<int:index>')
def history_detail(index):
    real_index = len(history) - index
    if real_index < 0 or real_index >= len(history):
        return jsonify({'error': 'Index out of range'}), 404
    record = history[real_index]
    return jsonify({
        'timestamp': record.get('timestamp', 'Unknown'),
        'summary': record['summary'],
        'details': record['details']
    })

@app.route('/')
def home():
    return render_template('index.html')

# ------------------------------------------------------------
# 模板下载路由
# ------------------------------------------------------------
@app.route('/download_template')
def download_template():
    template_df = pd.DataFrame(columns=[
        'Case', 'Province', 'City', 'Green label', 'Building height (m)',
        'Number of basement floors', 'Total building area (㎡)',
        'Main building material type', 'Prefabrication rate'
    ])
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        template_df.to_excel(writer, index=False)
    output.seek(0)
    return send_file(output, as_attachment=True, attachment_filename='batch_template.xlsx')

# ------------------------------------------------------------
# 批量预测路由
# ------------------------------------------------------------
@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    try:
        df = pd.read_excel(file)
    except Exception as e:
        return jsonify({'error': f'Failed to read Excel: {str(e)}'}), 400

    required_cols = ['Case', 'Province', 'City', 'Green label', 'Building height (m)',
                     'Number of basement floors', 'Total building area (㎡)',
                     'Main building material type', 'Prefabrication rate']
    for col in required_cols:
        if col not in df.columns:
            return jsonify({'error': f'Missing column: {col}'}), 400

    results = []
    errors = []
    for idx, row in df.iterrows():
        case = row['Case']
        province = row['Province']
        city = row['City']
        green = row['Green label']
        height = row['Building height (m)']
        basement = row['Number of basement floors']
        area = row['Total building area (㎡)']
        material = row['Main building material type']
        prefab = row['Prefabrication rate']

        key = (province, city)
        if key not in city_lookup:
            errors.append(f"Row {idx+2}: Province '{province}' City '{city}' not found or not supported (Tibet/Mild).")
            results.append({'Case': case, 'Embodied carbon emission': None})
            continue

        city_info = city_lookup[key]
        economic_level = city_info['economic_level']
        emission_factor = city_info['emission_factor']
        climate_type = city_info['climate_type']

        try:
            input_dict = {
                'Economic level': mappings['Economic level'][economic_level],
                'Provincial grid emission factor (kg CO₂e/kwh)': emission_factor,
                'Climate type': mappings['Climate type'][climate_type],
                'Green label': mappings['Green label'][green],
                'Building height (m)': height,
                'Number of basement floors': basement,
                'Total building area (㎡)': area,
                'Main building material type': mappings['Main building material type'][material],
                'Prefabrication rate': mappings['Prefabrication rate'][prefab]
            }
        except KeyError as e:
            errors.append(f"Row {idx+2}: Invalid value for {str(e)}")
            results.append({'Case': case, 'Embodied carbon emission': None})
            continue

        input_df = pd.DataFrame([input_dict])[feature_names]
        intensity = model.predict(input_df)[0]
        results.append({'Case': case, 'Embodied carbon emission': round(intensity, 2)})

    result_df = pd.DataFrame(results)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        result_df.to_excel(writer, index=False)
        if errors:
            error_df = pd.DataFrame({'Error': errors})
            error_df.to_excel(writer, sheet_name='Errors', index=False)
    output.seek(0)
    return send_file(output, attachment_filename='prediction_results.xlsx', as_attachment=True)

# ------------------------------------------------------------
# 随机预测路由
# ------------------------------------------------------------
@app.route('/random_predict', methods=['POST'])
def random_predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'Invalid JSON data'}), 400

    economic_level = data.get('economic_level')
    emission_factor = data.get('emission_factor')
    climate_type = data.get('climate_type')
    if not all([economic_level, emission_factor, climate_type]):
        return jsonify({'error': 'Missing location info'}), 400

    green_values = data.get('green_values', [])
    basement_values = data.get('basement_values', [])
    material_values = data.get('material_values', [])
    prefab_values = data.get('prefab_values', [])

    if not green_values or not basement_values or not material_values or not prefab_values:
        return jsonify({'error': 'Please select at least one value for each parameter (Green label, Basement, Material, Prefab).'}), 400

    height_mode = data.get('height_mode')
    if height_mode == 'fixed':
        heights = [float(data.get('height_fixed', 10))]
    else:
        start = float(data.get('height_start', 5))
        end = float(data.get('height_end', 50))
        step = float(data.get('height_step', 1))
        heights = []
        h = start
        while h <= end + 1e-9:
            heights.append(round(h, 2))
            h += step
        if heights[-1] != end:
            heights.append(end)
        heights = sorted(set(heights))

    area_mode = data.get('area_mode')
    if area_mode == 'fixed':
        areas = [float(data.get('area_fixed', 500))]
    else:
        start = float(data.get('area_start', 100))
        end = float(data.get('area_end', 1000))
        step = float(data.get('area_step', 50))
        areas = []
        a = start
        while a <= end + 1e-9:
            areas.append(round(a, 2))
            a += step
        if areas[-1] != end:
            areas.append(end)
        areas = sorted(set(areas))

    import itertools
    combinations = []
    for green, basement, material, prefab, height, area in itertools.product(
            green_values, basement_values, material_values, prefab_values, heights, areas
    ):
        combinations.append({
            'green': green,
            'basement': int(basement),
            'material': material,
            'prefab': prefab,
            'height': height,
            'area': area
        })

    input_list = []
    for comb in combinations:
        input_dict = {
            'Economic level': mappings['Economic level'][economic_level],
            'Provincial grid emission factor (kg CO₂e/kwh)': emission_factor,
            'Climate type': mappings['Climate type'][climate_type],
            'Green label': mappings['Green label'][comb['green']],
            'Building height (m)': comb['height'],
            'Number of basement floors': comb['basement'],
            'Total building area (㎡)': comb['area'],
            'Main building material type': mappings['Main building material type'][comb['material']],
            'Prefabrication rate': mappings['Prefabrication rate'][comb['prefab']]
        }
        input_list.append(input_dict)
    df_input = pd.DataFrame(input_list)[feature_names]
    intensities = model.predict(df_input).tolist()

    results = []
    for i, comb in enumerate(combinations):
        results.append({
            'green': comb['green'],
            'basement': comb['basement'],
            'material': comb['material'],
            'prefab': comb['prefab'],
            'height': comb['height'],
            'area': comb['area'],
            'intensity': round(intensities[i], 2)
        })

    if results:
        max_item = max(results, key=lambda x: x['intensity'])
        min_item = min(results, key=lambda x: x['intensity'])
    else:
        max_item = min_item = None

    return jsonify({
        'combinations': results,
        'max': max_item,
        'min': min_item
    })

# ------------------------------------------------------------
# 单例预测路由（包含历史保存 + 优化建议）
# ------------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    economic_level = request.form.get('Economic level')
    emission_factor = float(request.form.get('Provincial grid emission factor (kg CO₂e/kwh)'))
    climate_type = request.form.get('Climate type')

    building_type_names = request.form.getlist('building_type_name')
    building_counts = request.form.getlist('building_count')
    green_labels = request.form.getlist('Green label')
    building_heights = request.form.getlist('Building height (m)')
    basement_floors = request.form.getlist('Number of basement floors')
    areas = request.form.getlist('Total building area (㎡)')
    material_types = request.form.getlist('Main building material type')
    prefab_rates = request.form.getlist('Prefabrication rate')

    n_buildings = len(building_type_names)
    if n_buildings == 0:
        return "<h2>Error: No building types added.</h2><a href='/'>Back</a>"

    economic_avg = {
        'First-tier cities': 439.76,
        'New first-tier cities': 522.66,
        'Second-tier cities': 533.68,
        'Third-tier and below cities': 478.70
    }
    climate_avg = {
        'Severe Cold': 376.04,
        'Cold': 581.10,
        'Hot-Summer and Cold-Winter': 486.29,
        'Hot-Summer and Warm-Winter': 567.00
    }

    building_results = []
    total_project_emission = 0.0
    total_project_area = 0.0
    total_weighted_intensity = 0.0
    total_buildings = 0

    for i in range(n_buildings):
        name = building_type_names[i]
        count = int(building_counts[i])
        green = green_labels[i]
        height = float(building_heights[i])
        basement = int(basement_floors[i])
        area = float(areas[i])
        material = material_types[i]
        prefab = prefab_rates[i]

        input_dict = {
            'Economic level': mappings['Economic level'][economic_level],
            'Provincial grid emission factor (kg CO₂e/kwh)': emission_factor,
            'Climate type': mappings['Climate type'][climate_type],
            'Green label': mappings['Green label'][green],
            'Building height (m)': height,
            'Number of basement floors': basement,
            'Total building area (㎡)': area,
            'Main building material type': mappings['Main building material type'][material],
            'Prefabrication rate': mappings['Prefabrication rate'][prefab]
        }
        input_df = pd.DataFrame([input_dict])[feature_names]
        intensity = model.predict(input_df)[0]

        if height <= 27:
            height_avg = 444.35
            height_label = '≤ 27m'
        elif height <= 54:
            height_avg = 546.00
            height_label = '> 27m and ≤ 54m'
        elif height <= 100:
            height_avg = 525.93
            height_label = '> 54m and ≤ 100m'
        else:
            height_avg = 428.26
            height_label = '> 100m'

        total_area_this = area * count
        emission_this = intensity * total_area_this / 1000.0

        total_project_emission += emission_this
        total_project_area += total_area_this
        total_weighted_intensity += intensity * total_area_this
        total_buildings += count

        building_results.append({
            'name': name, 'count': count, 'intensity': intensity,
            'total_emission': emission_this, 'area_per_building': area,
            'total_area': total_area_this, 'green_label': green,
            'height': height, 'height_label': height_label,
            'basement': basement, 'material': material, 'prefab': prefab,
            'economic_avg': economic_avg.get(economic_level, 0),
            'climate_avg': climate_avg.get(climate_type, 0),
            'height_avg': height_avg
        })

    avg_intensity = total_weighted_intensity / total_project_area if total_project_area > 0 else 0

    # 保存历史记录（增加时间戳和详细输入）
    history.append({
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'summary': {
            'project_intensity': round(avg_intensity, 2),
            'project_emission': round(total_project_emission, 2),
            'project_area': round(total_project_area, 2),
            'num_building_types': n_buildings,
            'num_buildings': total_buildings
        },
        'details': building_results
    })

    # 项目汇总柱状图（仅经济等级和气候类型）
    project_avg_values = [
        economic_avg.get(economic_level, 0),
        climate_avg.get(climate_type, 0)
    ]
    project_your_values = [avg_intensity, avg_intensity]
    project_labels = [
        f"{economic_level} (avg: {project_avg_values[0]:.1f})",
        f"{climate_type} (avg: {project_avg_values[1]:.1f})"
    ]

    import json
    proj_your_json = json.dumps(project_your_values)
    proj_avg_json = json.dumps(project_avg_values)
    proj_labels_json = json.dumps(project_labels)

    project_html = f"""
    <div class="result-card">
        <h3>Project Summary</h3>
        <p><strong>Total Embodied Carbon Emission:</strong> {total_project_emission:.2f} tCO₂e</p>
        <p><strong>Weighted Average Intensity:</strong> {avg_intensity:.2f} kg CO₂e/m²</p>
        <p><strong>Total Building Area:</strong> {total_project_area:.1f} m²</p>
        <p><strong>Number of building types:</strong> {n_buildings}</p>
        <p><strong>Number of buildings:</strong> {total_buildings}</p>
        <div style="margin-top: 20px;">
            <h4>Project-level Comparison with Averages</h4>
            <canvas id="projectChart" width="600" height="300" style="max-width:100%; height:auto;"></canvas>
        </div>
    </div>
    """

    building_cards = ""
    building_charts_script = ""

    for idx, res in enumerate(building_results):
        # ---------- 开始生成优化建议 ----------
        # 1. 判断是否全部低于平均值
        if (res['intensity'] < res['economic_avg'] and
            res['intensity'] < res['climate_avg'] and
            res['intensity'] < res['height_avg']):
            advice_html = '<div class="advice-box"><p><strong>Optimization Recommendations:</strong> Embodied carbon intensity is below the average level.</p></div>'
        else:
            recommendations = []
            # 面积建议
            area_val = res['area_per_building']
            if 15000 <= area_val <= 20000:
                recommendations.append("It is recommended to keep the total building area out of the range of 15,000–20,000 m².")
            else:
                recommendations.append("It is recommended to reduce the total building area.")
            # 高度建议
            height_val = res['height']
            if 50 <= height_val <= 70:
                recommendations.append("It is recommended to keep the building height out of the range of 50–70 m.")
            else:
                recommendations.append("It is recommended to reduce the building height.")
            # 建材建议
            material_val = res['material']
            if material_val == "Steel":
                recommendations.append("It is suggested to include calculations for the recycling phase after the final design, prior to comparison with other schemes.")
            if height_val < 27 and material_val != "Brick":
                recommendations.append("The use of brick is recommended.")
            # 构建建议HTML
            if recommendations:
                advice_html = '<div class="advice-box"><p><strong>Ranking of optimization recommendations (from highest to lowest):</strong></p><ul>'
                for rec in recommendations:
                    advice_html += f"<li>{rec}</li>"
                advice_html += "</ul></div>"
            else:
                advice_html = ""
        # ---------- 优化建议生成结束 ----------

        table_row = f"""
        <tr>
            <td>{res['name']}</td>
            <td>{res['count']}</td>
            <td>{res['area_per_building']:.1f}</td>
            <td>{res['total_area']:.1f}</td>
            <td>{res['intensity']:.2f}</td>
            <td>{res['total_emission']:.2f}</td>
            <td>{res['green_label']}</td>
            <td>{res['height']:.1f}</td>
            <td>{res['basement']}</td>
            <td>{res['material']}</td>
            <td>{res['prefab']}</td>
        </tr>
        """
        categories = ['Economic level', 'Climate type', 'Building height']
        your_vals = [res['intensity'], res['intensity'], res['intensity']]
        avg_vals = [res['economic_avg'], res['climate_avg'], res['height_avg']]
        sub_labels = [
            f"{economic_level} (avg: {res['economic_avg']:.1f})",
            f"{climate_type} (avg: {res['climate_avg']:.1f})",
            f"{res['height_label']} (avg: {res['height_avg']:.1f})"
        ]
        labels_json = json.dumps(sub_labels)
        your_json = json.dumps(your_vals)
        avg_json = json.dumps(avg_vals)
        chart_id = f"chart_{idx}"

        building_cards += f"""
        <div class="result-card">
            <h3>Building Type: {res['name']}</h3>
            <table border="1" cellpadding="5" style="width:100%; border-collapse: collapse; margin-bottom: 20px;">
                <thead>
                    <tr><th>Count</th><th>Area per building (m²)</th><th>Total Area (m²)</th>
                    <th>Intensity (kg CO₂e/m²)</th><th>Total Emission (tCO₂e)</th>
                    <th>Green label</th><th>Height (m)</th><th>Basement</th><th>Material</th><th>Prefab rate</th></tr>
                </thead>
                <tbody>{table_row}</tbody>
            </table>
            {advice_html}
            <div style="margin-top: 20px;">
                <h4>Comparison with Average Levels</h4>
                <canvas id="{chart_id}" width="600" height="300" style="max-width:100%; height:auto;"></canvas>
            </div>
        </div>
        """
        building_charts_script += f"""
        (function() {{
            const ctx = document.getElementById('{chart_id}').getContext('2d');
            new Chart(ctx, {{
                type: 'bar',
                data: {{
                    labels: {labels_json},
                    datasets: [
                        {{ label: 'Your prediction (kg CO₂e/m²)', data: {your_json}, backgroundColor: 'rgba(255, 99, 132, 0.7)', borderColor: 'rgba(255, 99, 132, 1)', borderWidth: 1 }},
                        {{ label: 'Category average (kg CO₂e/m²)', data: {avg_json}, backgroundColor: 'rgba(54, 162, 235, 0.7)', borderColor: 'rgba(54, 162, 235, 1)', borderWidth: 1 }}
                    ]
                }},
                options: {{
                    responsive: true, maintainAspectRatio: true,
                    scales: {{ y: {{ beginAtZero: true, title: {{ display: true, text: 'kg CO₂e/m²' }} }}, x: {{ title: {{ display: true, text: 'Comparison dimension' }} }} }},
                    plugins: {{ tooltip: {{ callbacks: {{ label: function(context) {{ return context.dataset.label + ': ' + context.parsed.y.toFixed(2) + ' kg CO₂e/m²'; }} }} }}, legend: {{ position: 'top' }} }}
                }}
            }});
        }})();
        """

    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Prediction Result</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
        <script src="https://unpkg.com/chart.js@4.4.0/dist/chart.umd.min.js"></script>
        <style>
            body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: 50px auto; padding: 20px; background: #f5f5f5; }}
            .result-card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); margin-bottom: 30px; }}
            h2, h3, h4 {{ color: #2c3e50; }}
            a {{ display: inline-block; margin-top: 20px; margin-right: 15px; color: #2c3e50; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
            th {{ background-color: #f2f2f2; }}
            .advice-box {{
                background: #f8f9fa;
                padding: 10px 15px;
                margin: 15px 0;
                border-radius: 5px;
                border-left: 4px solid #2c3e50;
                font-size: 14px;
            }}
            .advice-box ul {{ margin: 5px 0 5px 20px; }}
        </style>
    </head>
    <body>
        <h2>Prediction Result</h2>
        {project_html}
        {building_cards}
        <div>
            <a href="/">← Back to Predictor</a>
            <a href="/history">View History (last 100)</a>
        </div>
        <script>
            (function() {{
                const ctx = document.getElementById('projectChart').getContext('2d');
                new Chart(ctx, {{
                    type: 'bar',
                    data: {{
                        labels: {proj_labels_json},
                        datasets: [
                            {{ label: 'Project average intensity (kg CO₂e/m²)', data: {proj_your_json}, backgroundColor: 'rgba(255, 99, 132, 0.7)', borderColor: 'rgba(255, 99, 132, 1)', borderWidth: 1 }},
                            {{ label: 'Category average (kg CO₂e/m²)', data: {proj_avg_json}, backgroundColor: 'rgba(54, 162, 235, 0.7)', borderColor: 'rgba(54, 162, 235, 1)', borderWidth: 1 }}
                        ]
                    }},
                    options: {{
                        responsive: true, maintainAspectRatio: true,
                        scales: {{ y: {{ beginAtZero: true, title: {{ display: true, text: 'kg CO₂e/m²' }} }}, x: {{ title: {{ display: true, text: 'Comparison dimension' }} }} }},
                        plugins: {{ tooltip: {{ callbacks: {{ label: function(context) {{ return context.dataset.label + ': ' + context.parsed.y.toFixed(2) + ' kg CO₂e/m²'; }} }} }}, legend: {{ position: 'top' }} }}
                    }}
                }});
            }})();
            {building_charts_script}
        </script>
    </body>
    </html>
    '''

# ------------------------------------------------------------
# 历史记录页面（包含导出功能）
# ------------------------------------------------------------
@app.route('/history')
def show_history():
    if not history:
        return "<html><body><h2>No predictions yet.</h2><a href='/'>Back</a></body></html>"
    rows = ""
    for idx, rec in enumerate(reversed(history), 1):
        summary = rec['summary']
        rows += f"""
        <tr>
            <td style="text-align:center">{idx}</td>
            <td style="text-align:center">{summary['project_intensity']}</td>
            <td style="text-align:center">{summary['project_emission']}</td>
            <td style="text-align:center">{summary['project_area']}</td>
            <td style="text-align:center">{summary['num_building_types']}</td>
            <td style="text-align:center">{summary['num_buildings']}</td>
            <td style="text-align:center"><button class="detail-btn" data-idx="{idx}">View Details</button></td>
        </tr>
        """
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Prediction History</title>
        <style>
            body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: 40px auto; background: #f5f5f5; }}
            .modal {{
                display: none;
                position: fixed;
                z-index: 1;
                left: 0;
                top: 0;
                width: 100%;
                height: 100%;
                overflow: auto;
                background-color: rgba(0,0,0,0.4);
            }}
            .modal-content {{
                background-color: #fefefe;
                margin: 5% auto;
                padding: 20px;
                border: 1px solid #888;
                width: 90%;
                max-width: 1200px;
                border-radius: 8px;
                overflow-x: auto;
            }}
            .close {{
                color: #aaa;
                float: right;
                font-size: 28px;
                font-weight: bold;
                cursor: pointer;
            }}
            .close:hover {{ color: black; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h2>Last {len(history)} Predictions</h2>
        <div style="margin-bottom: 20px;">
            <label>Export last N predictions: </label>
            <input type="number" id="exportCount" min="1" max="{len(history)}" value="{len(history)}" style="width: 80px;">
            <button id="exportLastBtn">Export Last N</button>
            <button id="exportAllBtn">Export All</button>
        </div>
        <table border="1" cellpadding="5" style="width:100%; border-collapse: collapse;">
            <thead>
                <tr>
                    <th>#</th><th>Avg Intensity (kg CO₂e/m²)</th><th>Total Emission (tCO₂e)</th>
                    <th>Total Area (m²)</th><th># Building Types</th><th># Buildings</th><th>Action</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
        <p><a href="/">← Back to Predictor</a></p>

        <div id="detailModal" class="modal">
            <div class="modal-content">
                <span class="close">&times;</span>
                <h3 id="modalTitle">Prediction Details</h3>
                <div id="modalBody">Loading...</div>
            </div>
        </div>

        <script>
            const modal = document.getElementById('detailModal');
            const span = document.getElementsByClassName('close')[0];
            span.onclick = function() {{ modal.style.display = 'none'; }}
            window.onclick = function(event) {{ if (event.target == modal) modal.style.display = 'none'; }}

            const detailBtns = document.querySelectorAll('.detail-btn');
            detailBtns.forEach(btn => {{
                btn.addEventListener('click', async function() {{
                    const idx = this.getAttribute('data-idx');
                    const response = await fetch(`/api/history_detail/${{idx}}`);
                    const data = await response.json();
                    if (data.error) {{
                        document.getElementById('modalBody').innerHTML = `<p style="color:red;">${{data.error}}</p>`;
                    }} else {{
                        let html = `<p><strong>Timestamp:</strong> ${{data.timestamp}}</p>`;
                        html += `<h4>Project Summary</h4><ul>`;
                        html += `<li>Weighted Average Intensity: ${{data.summary.project_intensity}} kg CO₂e/m²</li>`;
                        html += `<li>Total Emission: ${{data.summary.project_emission}} tCO₂e</li>`;
                        html += `<li>Total Area: ${{data.summary.project_area}} m²</li>`;
                        html += `<li>Number of Building Types: ${{data.summary.num_building_types}}</li>`;
                        html += `<li>Number of Buildings: ${{data.summary.num_buildings}}</li></ul>`;
                        html += `<h4>Building Types Details</h4>
                                <table border="1" style="width:100%; border-collapse: collapse;">
                                    <thead><tr>
                                        <th>Name</th><th>Count</th><th>Area per building (m²)</th><th>Total Area (m²)</th>
                                        <th>Intensity (kg CO₂e/m²)</th><th>Total Emission (tCO₂e)</th>
                                        <th>Green label</th><th>Height (m)</th><th>Basement</th><th>Material</th><th>Prefab rate</th>
                                    </tr></thead>
                                    <tbody>`;
                        data.details.forEach(d => {{
                            html += `<tr>
                                <td>${{d.name}}</td>
                                <td>${{d.count}}</td>
                                <td>${{d.area_per_building}}</td>
                                <td>${{d.total_area}}</td>
                                <td>${{d.intensity}}</td>
                                <td>${{d.total_emission}}</td>
                                <td>${{d.green_label}}</td>
                                <td>${{d.height}}</td>
                                <td>${{d.basement}}</td>
                                <td>${{d.material}}</td>
                                <td>${{d.prefab}}</td>
                            </tr>`;
                        }});
                        html += `</tbody></table>`;
                        document.getElementById('modalBody').innerHTML = html;
                    }}
                    modal.style.display = 'block';
                }});
            }});

            function exportHistory(indices) {{
                fetch('/export_history', {{
                    method: 'POST',
                    headers: {{'Content-Type': 'application/json'}},
                    body: JSON.stringify({{indices: indices}})
                }})
                .then(response => {{
                    if (!response.ok) return response.json().then(err => {{ throw new Error(err.error || 'Export failed'); }});
                    return response.blob();
                }})
                .then(blob => {{
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'history_export.xlsx';
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                }})
                .catch(error => alert('Export error: ' + error.message));
            }}

            document.getElementById('exportLastBtn').addEventListener('click', () => {{
                let count = parseInt(document.getElementById('exportCount').value);
                if (isNaN(count)) count = {len(history)};
                const indices = Array.from({{length: count}}, (_, i) => i+1);
                exportHistory(indices);
            }});
            document.getElementById('exportAllBtn').addEventListener('click', () => {{
                exportHistory('all');
            }});
        </script>
    </body>
    </html>
    '''

# ------------------------------------------------------------
# 导出历史记录路由
# ------------------------------------------------------------
@app.route('/export_history', methods=['POST'])
def export_history():
    data = request.get_json()
    if not data or 'indices' not in data:
        return jsonify({'error': 'No indices provided'}), 400
    indices = data['indices']
    if indices == 'all':
        indices = list(range(1, len(history)+1))
    else:
        indices = [int(i) for i in indices]

    export_data = []
    for idx in indices:
        real_index = len(history) - idx
        if real_index < 0 or real_index >= len(history):
            continue
        rec = history[real_index]
        summary = rec['summary']
        details = rec['details']
        timestamp = rec.get('timestamp', 'Unknown')
        for d in details:
            export_data.append({
                'Timestamp': timestamp,
                'Project Avg Intensity (kg CO₂e/m²)': summary['project_intensity'],
                'Project Total Emission (tCO₂e)': summary['project_emission'],
                'Project Total Area (m²)': summary['project_area'],
                'Project Building Types': summary['num_building_types'],
                'Project Total Buildings': summary['num_buildings'],
                'Building Type': d['name'],
                'Count': d['count'],
                'Area per building (m²)': d['area_per_building'],
                'Total Area (m²)': d['total_area'],
                'Intensity (kg CO₂e/m²)': d['intensity'],
                'Total Emission (tCO₂e)': d['total_emission'],
                'Green label': d['green_label'],
                'Height (m)': d['height'],
                'Basement floors': d['basement'],
                'Material': d['material'],
                'Prefab rate': d['prefab']
            })
    df = pd.DataFrame(export_data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    output.seek(0)
    return send_file(output, attachment_filename='history_export.xlsx', as_attachment=True)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=True)