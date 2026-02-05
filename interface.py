import ipywidgets as widgets
from IPython.display import display, HTML
import tempfile
import os
from voiceagent import voice_agent
from audio import sample_audio_path
# ═══════════════════════════════════════════════════════════════════════════════
# OPTION 1: File Upload (Works over SSH / Remote Jupyter)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("📁 OPTION 1: Upload Audio File (Recommended for SSH/Remote)")
print("=" * 70)
print("Upload a .wav, .mp3, .flac, .webm, or .ogg file from your local machine.\n")

# File upload widget
file_upload = widgets.FileUpload(
    accept='.wav,.mp3,.flac,.webm,.ogg,.m4a',
    multiple=False,
    description='Upload Audio',
    layout=widgets.Layout(width='300px')
)

uploaded_audio_path = None

def handle_upload(change):
    """Save uploaded file to disk."""
    global uploaded_audio_path
    if file_upload.value:
        # Handle both old dict format and new tuple format
        uploaded_files = file_upload.value
        
        if isinstance(uploaded_files, dict):
            # Old format: {'filename': {'content': bytes, ...}}
            uploaded_file = list(uploaded_files.values())[0]
            content = uploaded_file['content']
            filename = list(uploaded_files.keys())[0]
        else:
            # New format: tuple of FileUpload.FileInfo objects
            uploaded_file = uploaded_files[0]
            content = uploaded_file.content
            filename = uploaded_file.name
        
        # Save to temp file with original extension
        ext = os.path.splitext(filename)[1] or '.wav'
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
            f.write(content)
            uploaded_audio_path = f.name
        
        print(f"✅ Uploaded: {filename} → saved to {uploaded_audio_path}")

file_upload.observe(handle_upload, names='value')
display(file_upload)

# ═══════════════════════════════════════════════════════════════════════════════
# OPTION 2: Browser Microphone (Local Jupyter Only)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("🎙️ OPTION 2: Browser Microphone (Local Jupyter Only)")
print("=" * 70)
print("⚠️  This requires localhost or HTTPS. Will show 'Permission denied' over SSH.\n")

# HTML5 Audio Recorder with better error handling
html_recorder = HTML("""
<div style="padding: 20px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); border-radius: 12px; text-align: center; color: #eee; font-family: system-ui, -apple-system, sans-serif;">
    <h3 style="margin-top: 0; color: #00d4ff;">🎙️ Browser Microphone</h3>
    <p style="color: #aaa; font-size: 14px;"><strong>Note:</strong> Only works on localhost or HTTPS connections</p>
    <div id="controls" style="margin: 20px 0;">
        <button id="recordBtn" style="background: linear-gradient(135deg, #00b894 0%, #00cec9 100%); color: white; padding: 15px 30px; font-size: 16px; border: none; border-radius: 8px; margin: 5px; cursor: pointer; font-weight: 600; box-shadow: 0 4px 15px rgba(0,184,148,0.3);">
            🎙️ Start Recording
        </button>
        <button id="stopBtn" disabled style="background: linear-gradient(135deg, #e17055 0%, #d63031 100%); color: white; padding: 15px 30px; font-size: 16px; border: none; border-radius: 8px; margin: 5px; cursor: pointer; opacity: 0.5; font-weight: 600;">
            ⏹️ Stop Recording
        </button>
    </div>
    <div id="status" style="padding: 15px; font-weight: bold; color: #ffeaa7; background: rgba(255,255,255,0.1); border-radius: 8px; margin: 10px 0;"></div>
    <audio id="audioPlayback" controls style="margin-top: 20px; display: none; width: 100%;"></audio>
</div>

<script>
let mediaRecorder;
let audioChunks = [];

const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const status = document.getElementById('status');
const audioPlayback = document.getElementById('audioPlayback');

// Check if we're on a secure context
if (!window.isSecureContext) {
    status.innerHTML = '⚠️ <strong>Not a secure context.</strong> Microphone requires localhost or HTTPS.<br>👉 Use the <strong>File Upload</strong> option above instead.';
    status.style.color = '#fab1a0';
    recordBtn.disabled = true;
    recordBtn.style.opacity = '0.5';
}

recordBtn.onclick = async () => {
    try {
        status.textContent = '🔄 Requesting microphone access...';
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];
        
        mediaRecorder.ondataavailable = (event) => {
            audioChunks.push(event.data);
        };
        
        mediaRecorder.onstop = () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            const audioUrl = URL.createObjectURL(audioBlob);
            audioPlayback.src = audioUrl;
            audioPlayback.style.display = 'block';
            status.innerHTML = '✅ Recording saved! Click <strong>Process Audio</strong> below.';
            status.style.color = '#55efc4';
            
            // Store blob for later use
            window.recordedAudioBlob = audioBlob;
        };
        
        mediaRecorder.start();
        status.textContent = '🎙️ Recording... Speak now!';
        status.style.color = '#74b9ff';
        recordBtn.disabled = true;
        recordBtn.style.opacity = '0.5';
        stopBtn.disabled = false;
        stopBtn.style.opacity = '1';
        
    } catch(err) {
        let errorMsg = err.message;
        let helpText = '';
        
        if (err.name === 'NotAllowedError' || errorMsg.includes('Permission denied')) {
            helpText = '<br>👉 Use the <strong>File Upload</strong> option above instead (works over SSH).';
        } else if (err.name === 'NotFoundError') {
            helpText = '<br>👉 No microphone detected. Use <strong>File Upload</strong> instead.';
        }
        
        status.innerHTML = '❌ ' + errorMsg + helpText;
        status.style.color = '#fab1a0';
    }
};

stopBtn.onclick = () => {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
        recordBtn.disabled = false;
        recordBtn.style.opacity = '1';
        stopBtn.disabled = true;
        stopBtn.style.opacity = '0.5';
    }
};
</script>
""")

display(html_recorder)

# ═══════════════════════════════════════════════════════════════════════════════
# Process Button (Works with either option)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("▶️  PROCESS AUDIO")
print("=" * 70)

process_button = widgets.Button(
    description="🎤 Process Audio",
    button_style='success',
    layout=widgets.Layout(width='300px', height='50px')
)

# Option to use sample audio for testing
use_sample_checkbox = widgets.Checkbox(
    value=False,
    description='Use sample audio (robotics.flac) for testing',
    layout=widgets.Layout(width='400px')
)

output_widget = widgets.Output()

def on_process_click(b):
    """Process the uploaded or recorded audio."""
    global uploaded_audio_path
    
    with output_widget:
        output_widget.clear_output()
        
        # Determine which audio file to use
        if use_sample_checkbox.value:
            audio_file = sample_audio_path
            print(f"📂 Using sample audio: {audio_file}")
        elif uploaded_audio_path and os.path.exists(uploaded_audio_path):
            audio_file = uploaded_audio_path
            print(f"📂 Using uploaded audio: {audio_file}")
        else:
            print("❌ No audio file available!")
            print("   → Upload a file using Option 1, OR")
            print("   → Record using Option 2 (local only), OR")
            print("   → Check 'Use sample audio' for testing")
            return
        
        print("\n🎤 Processing voice input...")
        print("=" * 70)
        
        result = voice_agent.run_voice(audio_file, verbose=True)
        
        print("\n" + "=" * 70)
        print("📋 FINAL RESULTS")
        print("=" * 70)
        
        if "error" in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"📝 Transcription: {result['query']}")
            print(f"\n🤖 Response:\n{result['response']}")
            print(f"\n🛡️ Safety: {'✅ SAFE' if result['is_safe'] else '⚠️ UNSAFE'}")
        print("=" * 70)

process_button.on_click(on_process_click)

display(use_sample_checkbox)
display(process_button)
display(output_widget)
