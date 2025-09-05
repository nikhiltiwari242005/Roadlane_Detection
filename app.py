# app.py

import os
import re
from flask import Flask, request, render_template, redirect, url_for, flash, Response, send_from_directory

from werkzeug.utils import secure_filename
import lane_detector  # Import our lane detection module

# Configure the upload folder and allowed extensions
UPLOAD_FOLDER = 'static/uploads/'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey'  # Needed for flashing messages


def allowed_file(filename):
    """Checks if the uploaded file has an allowed extension."""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']

        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(input_path)

            flash('File successfully uploaded and processing started...')
            output_video_path = lane_detector.process_video(input_path)

            if output_video_path:
                # Instead of passing the path, we'll just tell the template
                # that processing is done. The template will then request the video
                # from our new streaming route.
                return render_template('index.html', video_processed=True)
            else:
                flash('Error processing video.')
                return redirect(request.url)

    return render_template('index.html', video_processed=False)


@app.route('/video_feed')
def video_feed():
    """
    This is the new video streaming route.
    It properly handles HTTP Range Requests to allow seeking and playback.
    """
    return send_from_directory('static/uploads', 'output_video.mp4', as_attachment=False)


if __name__ == '__main__':
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    app.run(debug=True)
