from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib
import matplotlib
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
import os

# ✅ Use Non-GUI Backend for Matplotlib (Prevents crashes)
matplotlib.use('Agg')

app = Flask(__name__)

# Load ML model
try:
    model = joblib.load("student_performance_model.pkl")
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# Load dataset for visualization
try:
    data = pd.read_csv("student_performance.csv")
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# 📊 Generate Student Performance Graph
def generate_performance_chart():
    try:
        plt.figure(figsize=(6, 4))
        plt.bar(data.index, data['Final Exam'], color='skyblue')
        plt.xlabel("Student Index")
        plt.ylabel("Final Exam Score")
        plt.title("Past Student Performance")
        plt.savefig("static/performance_chart.png")
        plt.close()
        print("✅ Performance chart generated successfully!")
    except Exception as e:
        print(f"❌ Error generating performance chart: {e}")

# 📚 Get Study Tips Based on Predicted Score
def get_study_tips(predicted_score):
    if predicted_score > 85:
        return "Excellent! Keep up the great work and focus on advanced topics."
    elif predicted_score > 70:
        return "Good job! Try practicing more quizzes and sample tests."
    else:
        return "You need improvement. Focus on weak areas and use online resources."

# 📄 Generate Report Card (Now Includes Study Tips)
def generate_report_card(name, uid, prediction, study_tips):
    sanitized_name = name.replace(" ", "_")
    file_name = f"report_card_{sanitized_name}_{uid}.pdf"
    file_path = f"static/{file_name}"

    try:
        c = canvas.Canvas(file_path)
        c.setFont("Helvetica", 14)
        c.drawString(100, 780, "📄 Student Performance Report")
        c.setFont("Helvetica-Bold", 12)
        c.drawString(100, 750, f"👤 Name: {name}")
        c.drawString(100, 730, f"🆔 UID: {uid}")
        c.drawString(100, 710, f"📊 Predicted Final Exam Score: {prediction}")
        c.drawString(100, 690, f"📚 Study Tips: {study_tips}")  # Added Study Tips

        c.save()
        print(f"✅ Report card generated: {file_path}")
        return file_name
    except Exception as e:
        print(f"❌ Error generating report card: {e}")
        return None

# 🎯 Home Route
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    study_tips = None
    report_filename = None

    if request.method == 'POST':
        try:
            name = request.form['name'].strip()
            uid = request.form['uid'].strip()
            attendance = float(request.form['attendance'])
            assignment = float(request.form['assignment'])
            quiz = float(request.form['quiz'])
            midterm = float(request.form['midterm'])

            print(f"📌 Inputs: Name={name}, UID={uid}, Attendance={attendance}, Assignment={assignment}, Quiz={quiz}, Mid-Term={midterm}")

            # Ensure correct feature names
            features = pd.DataFrame([[attendance, assignment, quiz, midterm]], 
                                    columns=['Attendance (%)', 'Assignment', 'Quiz', 'Mid-Term'])
            
            prediction = model.predict(features)[0]
            study_tips = get_study_tips(prediction)

            print(f"✅ Prediction: {prediction}")
            generate_performance_chart()
            report_filename = generate_report_card(name, uid, prediction, study_tips)

        except Exception as e:
            print(f"❌ Error processing request: {e}")

    return render_template('index.html', prediction=prediction, study_tips=study_tips, report_filename=report_filename)

# 📥 Download Report Card
@app.route('/download_report/<filename>')
def download_report(filename):
    file_path = f"static/{filename}"
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    else:
        return "Report not found!", 404

# ✅ Prevent Multi-Threading & Auto-Reload (Fixes Crashes)
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, threaded=False)
