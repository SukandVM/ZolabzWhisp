// ==================== PERMISSION HANDLING ====================

const IMAGE_INTERVAL_MS = 42;
const AUDIO_INTERVAL_MS = 3000;

let isRecording = false;
let recordingStartTime = null;

async function requestPermissions() {
    const permissionsAlert = document.getElementById('permissions-alert');
    
    try {
        console.log('Requesting permissions...');
        
        // Request both camera and microphone
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: true, 
            audio: true 
        });
        
        console.log('✓ Permissions granted!');
        console.log('Video tracks:', stream.getVideoTracks());
        console.log('Audio tracks:', stream.getAudioTracks());
        
        // Stop all tracks
        stream.getTracks().forEach(track => {
            console.log('Stopping track:', track.label);
            track.stop();
        });
        
        // Hide permissions alert
        permissionsAlert.style.display = 'none';
        
        // Re-enumerate devices to get labels
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cameraSelect = document.getElementById('camera-select');
        
        // Clear existing options except first
        while (cameraSelect.options.length > 1) {
            cameraSelect.remove(1);
        }
        
        let cameraCount = 0;
        devices.forEach(device => {
            if (device.kind === 'videoinput' && device.deviceId) {
                cameraCount++;
                const opt = document.createElement('option');
                opt.value = device.deviceId;
                opt.innerText = device.label || `Camera ${cameraCount}`;
                cameraSelect.appendChild(opt);
            }
        });
        
        console.log(`✓ Found ${cameraCount} cameras with labels`);
        
        alert('✓ Permissions granted! You can now start recording.');
        
    } catch (err) {
        console.error('❌ Permission error:', err);
        alert('Permission denied: ' + err.message + '\n\nPlease:\n1. Click the camera/microphone icon in the address bar\n2. Allow access\n3. Try again');
    }
}

// ==================== HELPER FUNCTIONS ====================

function getSpeakerColor(speaker) {
    const colors = {
        'SPEAKER_00': '#0d6efd',
        'SPEAKER_01': '#198754',
        'SPEAKER_02': '#dc3545',
        'SPEAKER_03': '#ffc107',
        'SPEAKER_04': '#6f42c1',
        'SPEAKER_05': '#fd7e14',
    };
    return colors[speaker] || '#6c757d';
}

function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function updateRecordingDuration(duration) {
    const durationEl = document.getElementById('recording-duration');
    if (durationEl) {
        durationEl.textContent = `Duration: ${duration.toFixed(1)}s`;
    }
}

function showProcessingStatus() {
    document.getElementById('processing-status').style.display = 'block';
    document.getElementById('recording-indicator').classList.remove('active');
}

function hideProcessingStatus() {
    document.getElementById('processing-status').style.display = 'none';
}

function displayResults(data) {
    hideProcessingStatus();
    
    const resultsCard = document.getElementById('results-card');
    const summaryDiv = document.getElementById('results-summary');
    const transcriptDiv = document.getElementById('full-transcript');
    const segmentsDiv = document.getElementById('detailed-segments');
    
    // Show results card
    resultsCard.style.display = 'block';
    
    // Display summary
    summaryDiv.innerHTML = `
        <div class="row">
            <div class="col-md-3">
                <div class="text-center p-3 bg-light rounded">
                    <h3 class="mb-0">${data.num_speakers}</h3>
                    <small class="text-muted">Speakers</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="text-center p-3 bg-light rounded">
                    <h3 class="mb-0">${data.segments.length}</h3>
                    <small class="text-muted">Segments</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="text-center p-3 bg-light rounded">
                    <h3 class="mb-0">${formatTime(data.duration)}</h3>
                    <small class="text-muted">Duration</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="text-center p-3 bg-light rounded">
                    <h3 class="mb-0">${data.language.toUpperCase()}</h3>
                    <small class="text-muted">Language</small>
                </div>
            </div>
        </div>
    `;
    
    // Display full transcript
    transcriptDiv.textContent = data.full_text;
    
    // Display detailed segments
    segmentsDiv.innerHTML = '';
    data.segments.forEach((seg, idx) => {
        const color = getSpeakerColor(seg.speaker);
        const segmentDiv = document.createElement('div');
        segmentDiv.className = 'segment-item';
        segmentDiv.style.borderLeftColor = color;
        
        segmentDiv.innerHTML = `
            <div class="d-flex justify-content-between align-items-start mb-2">
                <span class="speaker-badge" style="background-color: ${color}; color: white;">
                    ${seg.speaker}
                </span>
                <small class="text-muted">${formatTime(seg.start)} - ${formatTime(seg.end)}</small>
            </div>
            <div>${seg.text}</div>
        `;
        
        segmentsDiv.appendChild(segmentDiv);
    });
    
    // Scroll to results
    resultsCard.scrollIntoView({ behavior: 'smooth' });
}

// ==================== FACE DETECTION ====================

const drawFaceRectangles = (video, canvas, faces) => {
    const ctx = canvas.getContext('2d');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#49fb35";
    ctx.lineWidth = 2;
    
    for (const [x, y, width, height] of faces.faces) {
        ctx.beginPath();
        ctx.rect(x, y, width, height);
        ctx.stroke();
    }
};

const updateStatus = (type, connected) => {
    const indicator = document.getElementById(`status-indicator-${type}`);
    const text = document.getElementById(`status-text-${type}`);
    const startBtn = document.getElementById('button-start');
    const stopBtn = document.getElementById('button-stop');
    const label = type === 'video' ? 'Video' : 'Audio';
    
    if (connected) {
        indicator.className = 'status-indicator status-connected';
        text.textContent = `${label}: Connected`;
        if (type === 'video') {
            startBtn.style.display = 'none';
            stopBtn.style.display = 'block';
        }
    } else {
        indicator.className = 'status-indicator status-disconnected';
        text.textContent = `${label}: Disconnected`;
        if (type === 'video') {
            startBtn.style.display = 'block';
            stopBtn.style.display = 'none';
        }
    }
};

const startFaceDetection = (video, canvas, deviceId) => {
    const socket = new WebSocket('ws://localhost:8000/face-detection');
    let intervalId;
    const captureCanvas = document.createElement('canvas');
    const captureCtx = captureCanvas.getContext('2d');
    
    socket.addEventListener('open', function() {
        console.log('Face detection WebSocket connected');
        updateStatus('video', true);
        
        console.log('Requesting camera with deviceId:', deviceId);
        
        navigator.mediaDevices.getUserMedia({
            audio: false,
            video: { 
                deviceId: { exact: deviceId },
                width: { ideal: 640, max: 1280 },
                height: { ideal: 480, max: 720 }
            },
        }).then(function(stream) {
            console.log('✓ Camera stream obtained');
            console.log('Video tracks:', stream.getVideoTracks());
            
            video.srcObject = stream;
            
            video.onloadedmetadata = () => {
                console.log('Video metadata loaded');
            };
            
            video.play().then(() => {
                console.log('✓ Video playing');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                captureCanvas.width = video.videoWidth;
                captureCanvas.height = video.videoHeight;
                
                console.log(`Video dimensions: ${video.videoWidth}x${video.videoHeight}`);
                
                intervalId = setInterval(() => {
                    captureCtx.drawImage(video, 0, 0);
                    captureCanvas.toBlob((blob) => {
                        if (socket.readyState === WebSocket.OPEN) {
                            socket.send(blob);
                        }
                    }, 'image/jpeg');
                }, IMAGE_INTERVAL_MS);
            }).catch(err => {
                console.error('❌ Error playing video:', err);
                alert('Failed to play video: ' + err.message);
            });
        }).catch(err => {
            console.error('❌ Camera access error:', err);
            alert('Failed to access camera. Error: ' + err.name + '\n' + err.message + '\n\nPlease check:\n1. Camera is not in use by another app\n2. Browser has camera permission\n3. Camera is properly connected');
            updateStatus('video', false);
        });
    });
    
    socket.addEventListener('error', function(err) {
        console.error('WebSocket error:', err);
    });
    
    socket.addEventListener('message', function(event) {
        drawFaceRectangles(video, canvas, JSON.parse(event.data));
    });
    
    socket.addEventListener('close', function() {
        console.log('Face detection WebSocket closed');
        updateStatus('video', false);
        clearInterval(intervalId);
        if (video.srcObject) {
            video.srcObject.getTracks().forEach(track => {
                console.log('Stopping video track:', track.label);
                track.stop();
            });
            video.srcObject = null;
        }
    });
    
    return socket;
};

// ==================== SESSION RECORDING ====================

const startSessionRecording = () => {
    const socket = new WebSocket('ws://localhost:8000/speech-recording');
    let mediaRecorder;
    let audioChunks = [];
    
    socket.addEventListener('open', function() {
        console.log('Speech recording WebSocket connected');
        updateStatus('audio', true);
        isRecording = true;
        recordingStartTime = Date.now();
        document.getElementById('recording-indicator').classList.add('active');
        
        console.log('Requesting microphone access...');
        
        navigator.mediaDevices.getUserMedia({ 
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            } 
        })
            .then(stream => {
                console.log('✓ Microphone access granted');
                console.log('Audio tracks:', stream.getAudioTracks());
                
                mediaRecorder = new MediaRecorder(stream, {
                    mimeType: 'audio/webm'
                });
                
                mediaRecorder.ondataavailable = (event) => {
                    if (event.data.size > 0) {
                        audioChunks.push(event.data);
                        console.log('Audio chunk recorded:', event.data.size, 'bytes');
                    }
                };
                
                mediaRecorder.onstop = () => {
                    console.log('MediaRecorder stopped, chunks:', audioChunks.length);
                    
                    if (audioChunks.length > 0 && socket.readyState === WebSocket.OPEN) {
                        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                        console.log('Sending audio blob:', audioBlob.size, 'bytes');
                        socket.send(audioBlob);
                        audioChunks = [];
                    }
                    
                    // Continue recording if still active
                    if (isRecording && socket.readyState === WebSocket.OPEN) {
                        setTimeout(() => {
                            if (mediaRecorder && mediaRecorder.state === 'inactive') {
                                console.log('Restarting recording...');
                                mediaRecorder.start();
                                setTimeout(() => mediaRecorder.stop(), AUDIO_INTERVAL_MS);
                            }
                        }, 100);
                    }
                };
                
                mediaRecorder.onerror = (event) => {
                    console.error('❌ MediaRecorder error:', event.error);
                };
                
                // Start recording
                console.log('Starting MediaRecorder...');
                mediaRecorder.start();
                console.log('MediaRecorder state:', mediaRecorder.state);
                
                setTimeout(() => {
                    if (mediaRecorder.state === 'recording') {
                        console.log('Stopping first chunk...');
                        mediaRecorder.stop();
                    }
                }, AUDIO_INTERVAL_MS);
            })
            .catch(err => {
                console.error('❌ Microphone access error:', err);
                alert('Failed to access microphone. Error: ' + err.name + '\n' + err.message + '\n\nPlease check:\n1. Browser has microphone permission\n2. Microphone is properly connected\n3. No other app is using the microphone');
                updateStatus('audio', false);
                isRecording = false;
            });
    });
    
    socket.addEventListener('message', function(event) {
        const data = JSON.parse(event.data);
        console.log('Message from server:', data);
        
        if (data.type === 'recording') {
            // Update recording duration
            updateRecordingDuration(data.duration);
        } else if (data.type === 'processing') {
            // Show processing status
            console.log('Processing started');
            showProcessingStatus();
        } else if (data.type === 'result') {
            // Display results
            console.log('Results received');
            if (data.error) {
                alert('Error: ' + data.error);
                hideProcessingStatus();
            } else {
                displayResults(data);
            }
        }
    });
    
    socket.addEventListener('error', function(err) {
        console.error('WebSocket error:', err);
    });
    
    socket.addEventListener('close', function() {
        console.log('Speech recording WebSocket closed');
        updateStatus('audio', false);
        isRecording = false;
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            console.log('Stopping MediaRecorder...');
            mediaRecorder.stop();
        }
        if (mediaRecorder && mediaRecorder.stream) {
            mediaRecorder.stream.getTracks().forEach(track => {
                console.log('Stopping audio track:', track.label);
                track.stop();
            });
        }
    });
    
    return { socket, getRecorder: () => mediaRecorder };
};

// ==================== DOWNLOAD TRANSCRIPT ====================

document.getElementById('download-transcript')?.addEventListener('click', () => {
    const transcript = document.getElementById('full-transcript').textContent;
    const blob = new Blob([transcript], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `interview-transcript-${new Date().toISOString().slice(0,10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
});

document.getElementById('new-recording')?.addEventListener('click', () => {
    document.getElementById('results-card').style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ==================== INITIALIZATION ====================

window.addEventListener('DOMContentLoaded', () => {
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const cameraSelect = document.getElementById('camera-select');
    const stopBtn = document.getElementById('button-stop');
    const permissionsAlert = document.getElementById('permissions-alert');
    let videoSocket, audioConnection;
    
    console.log('Application loaded, requesting camera permissions...');
    
    // Attach permission button handler first
    document.getElementById('request-permissions')?.addEventListener('click', requestPermissions);
    
    // Auto-request camera permission on load
    navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        .then(stream => {
            console.log('✓ Camera permission granted');
            // Stop the permission stream immediately
            stream.getTracks().forEach(track => {
                console.log('Stopping track:', track.label);
                track.stop();
            });
            
            // Hide permissions alert since we got permission
            if (permissionsAlert) {
                permissionsAlert.style.display = 'none';
            }
            
            // Now enumerate all devices
            return navigator.mediaDevices.enumerateDevices();
        })
        .then((devices) => {
            console.log('Found devices:', devices.length);
            let cameraCount = 0;
            
            for (const device of devices) {
                console.log('Device:', device.kind, device.label, device.deviceId);
                
                if (device.kind === 'videoinput' && device.deviceId) {
                    cameraCount++;
                    const opt = document.createElement('option');
                    opt.value = device.deviceId;
                    opt.innerText = device.label || `Camera ${cameraCount}`;
                    cameraSelect.appendChild(opt);
                }
            }
            
            console.log(`✓ Found ${cameraCount} cameras`);
            
            if (cameraCount === 0) {
                alert('No cameras found! Please check your camera connection.');
            }
        })
        .catch(err => {
            console.error('❌ Camera permission error:', err);
            // Show permissions alert if auto-request failed
            if (permissionsAlert) {
                permissionsAlert.style.display = 'block';
            }
            console.log('Please click "Request Permissions" button to grant access manually.');
        });
    
    // Start recording
    document.getElementById('form-connect').addEventListener('submit', (e) => {
        e.preventDefault();
        
        if (videoSocket) videoSocket.close();
        if (audioConnection) audioConnection.socket.close();
        
        const deviceId = cameraSelect.selectedOptions[0]?.value;
        if (deviceId) {
            // Hide previous results
            document.getElementById('results-card').style.display = 'none';
            
            // Start face detection
            videoSocket = startFaceDetection(video, canvas, deviceId);
            
            // Start session recording
            audioConnection = startSessionRecording();
        } else {
            alert('Please select a camera first');
        }
    });
    
    // Stop recording and process
    stopBtn.addEventListener('click', () => {
        if (audioConnection && audioConnection.socket.readyState === WebSocket.OPEN) {
            // Send stop command
            audioConnection.socket.send('STOP_RECORDING');
            isRecording = false;
        }
        
        if (videoSocket) {
            videoSocket.close();
            videoSocket = null;
        }
    });
});