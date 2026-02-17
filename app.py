"""
Flask backend for Student Performance Prediction System.
"""
import os
import sqlite3
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify

app = Flask(__name__)
DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'students.db')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'student_model.pkl')

model = joblib.load(MODEL_PATH)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            attendance REAL NOT NULL,
            internal_marks REAL NOT NULL,
            previous_marks REAL NOT NULL,
            study_hours REAL NOT NULL,
            backlogs INTEGER NOT NULL,
            prediction TEXT NOT NULL,
            probability REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()


init_db()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/student')
def student_form():
    return render_template('student.html')


@app.route('/predict', methods=['POST'])
def predict():
    name = request.form['name']
    attendance = float(request.form['attendance'])
    internal_marks = float(request.form['internal_marks'])
    previous_marks = float(request.form['previous_marks'])
    study_hours = float(request.form['study_hours'])
    backlogs = int(request.form['backlogs'])

    features = np.array([[attendance, internal_marks, previous_marks, study_hours, backlogs]])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    result = 'Pass' if prediction == 1 else 'Fail'
    pass_prob = round(probability[1] * 100, 1)

    conn = get_db()
    cursor = conn.execute(
        'INSERT INTO students (name, attendance, internal_marks, previous_marks, study_hours, backlogs, prediction, probability) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        (name, attendance, internal_marks, previous_marks, study_hours, backlogs, result, pass_prob)
    )
    student_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return render_template('result.html', name=name, prediction=result, probability=pass_prob, student_id=student_id,
                           attendance=attendance, internal_marks=internal_marks, previous_marks=previous_marks,
                           study_hours=study_hours, backlogs=backlogs)


@app.route('/teacher')
def teacher_dashboard():
    conn = get_db()
    students = conn.execute('SELECT * FROM students ORDER BY created_at DESC').fetchall()
    conn.close()

    total = len(students)
    pass_count = sum(1 for s in students if s['prediction'] == 'Pass')
    fail_count = total - pass_count
    pass_pct = round((pass_count / total * 100), 1) if total > 0 else 0

    return render_template('teacher.html', students=students, total=total,
                           pass_count=pass_count, fail_count=fail_count, pass_pct=pass_pct)


@app.route('/student/lookup', methods=['GET', 'POST'])
def student_lookup():
    if request.method == 'POST':
        student_id = request.form.get('student_id', '').strip()
        if not student_id:
            return render_template('lookup.html', error='Please enter a Student ID.')
        conn = get_db()
        student = conn.execute('SELECT * FROM students WHERE id = ?', (student_id,)).fetchone()
        conn.close()
        if student:
            return render_template('result.html', name=student['name'], prediction=student['prediction'],
                                   probability=student['probability'], student_id=student['id'],
                                   attendance=student['attendance'], internal_marks=student['internal_marks'],
                                   previous_marks=student['previous_marks'], study_hours=student['study_hours'],
                                   backlogs=student['backlogs'])
        return render_template('lookup.html', error=f'No student found with ID {student_id}.')
    return render_template('lookup.html')


@app.route('/teacher/delete/<int:student_id>', methods=['POST'])
def delete_student(student_id):
    conn = get_db()
    conn.execute('DELETE FROM students WHERE id = ?', (student_id,))
    conn.commit()
    conn.close()
    return redirect(url_for('teacher_dashboard'))


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
