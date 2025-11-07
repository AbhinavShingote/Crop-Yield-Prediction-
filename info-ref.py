@app.route('/References.html')
def references():
    return render_template('References.html')

@app.route('/Info.html')
def info():
    return render_template('Info.html')
