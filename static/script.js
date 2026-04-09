document.addEventListener('DOMContentLoaded', () => {
    const videoUpload = document.getElementById('video-upload');
    const uploadBtn = document.getElementById('upload-btn');
    const progressBarContainer = document.getElementById('progress-container');
    const progressBar = document.getElementById('progress-bar');
    const resultsContainer = document.getElementById('results-container');
    const uploadLabel = document.querySelector('.upload-label');

    videoUpload.addEventListener('change', () => {
        if (videoUpload.files.length > 0) {
            uploadLabel.textContent = videoUpload.files[0].name;
        } else {
            uploadLabel.textContent = 'Choose Video';
        }
    });

    uploadBtn.addEventListener('click', async () => {
        if (videoUpload.files.length === 0) {
            alert('Please select a video file first.');
            return;
        }

        const videoFile = videoUpload.files[0];
        const formData = new FormData();
        formData.append('video', videoFile);

        progressBarContainer.style.display = 'block';
        progressBar.style.width = '0%';
        progressBar.textContent = '0%';
        resultsContainer.innerHTML = '';

        try {
            const xhr = new XMLHttpRequest();

            xhr.upload.addEventListener('progress', (event) => {
                if (event.lengthComputable) {
                    const percentComplete = (event.loaded / event.total) * 100;
                    progressBar.style.width = percentComplete + '%';
                    progressBar.textContent = Math.round(percentComplete) + '%';
                }
            });

            xhr.open('POST', '/label-video/', true);

            xhr.onload = async () => {
                if (xhr.status === 200) {
                    const data = JSON.parse(xhr.responseText);
                    resultsContainer.innerHTML = `<p>Processing complete! Result ID: ${data.result_id}</p><p>Fetching results...</p>`;
                    
                    // Poll for results
                    const interval = setInterval(async () => {
                        try {
                            const response = await fetch(`/results/${data.result_id}`);
                            if (response.ok) {
                                const results = await response.json();
                                clearInterval(interval);
                                displayResults(results);
                            } else if (response.status !== 404) {
                                clearInterval(interval);
                                resultsContainer.innerHTML = `<p>Error fetching results: ${response.statusText}</p>`;
                            }
                        } catch (error) {
                            clearInterval(interval);
                            resultsContainer.innerHTML = `<p>Error fetching results: ${error.message}</p>`;
                        }
                    }, 2000);
                } else {
                    resultsContainer.innerHTML = `<p>Error uploading video: ${xhr.statusText}</p>`;
                }
            };

            xhr.onerror = () => {
                resultsContainer.innerHTML = '<p>An error occurred during the upload.</p>';
            };

            xhr.send(formData);

        } catch (error) {
            resultsContainer.innerHTML = `<p>Error: ${error.message}</p>`;
        }
    });

    function displayResults(results) {
        resultsContainer.innerHTML = '<h2>Results</h2>';
        if (results.length === 0) {
            resultsContainer.innerHTML += '<p>No objects detected.</p>';
            return;
        }

        results.forEach(frameResult => {
            const frameDiv = document.createElement('div');
            frameDiv.classList.add('frame-result');
            
            let content = `<h3>Frame ${frameResult.frame}</h3>`;
            if (frameResult.detections && frameResult.detections.length > 0) {
                content += '<ul>';
                frameResult.detections.forEach(det => {
                    content += `<li>${det.label} (${(det.confidence * 100).toFixed(2)}%)</li>`;
                });
                content += '</ul>';
            } else if(frameResult.label) {
                 content += `<p>${frameResult.label} (${(frameResult.confidence * 100).toFixed(2)}%)</p>`;
            } else {
                content += '<p>No objects detected in this frame.</p>';
            }
            frameDiv.innerHTML = content;
            resultsContainer.appendChild(frameDiv);
        });
    }
});
