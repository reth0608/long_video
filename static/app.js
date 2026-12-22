/**
 * AI Video Generator - Frontend JavaScript
 */

// State
let currentJobId = null;
let pollInterval = null;

// DOM Elements
const generateForm = document.getElementById('generateForm');
const generateBtn = document.getElementById('generateBtn');
const progressCard = document.getElementById('progressCard');
const videoCard = document.getElementById('videoCard');
const videoPlayer = document.getElementById('videoPlayer');
const videoSource = document.getElementById('videoSource');
const videosList = document.getElementById('videosList');

// Stage order for progress tracking
const STAGES = ['scene_splitting', 'shot_planning', 'clip_generation', 'audio_generation', 'stitching'];

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadPreviousVideos();
    setupEventListeners();
});

function setupEventListeners() {
    // Form submission
    generateForm.addEventListener('submit', handleGenerate);
    
    // New video button
    document.getElementById('newVideoBtn')?.addEventListener('click', () => {
        videoCard.style.display = 'none';
        progressCard.style.display = 'none';
        generateForm.reset();
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });
    
    // Download button
    document.getElementById('downloadBtn')?.addEventListener('click', () => {
        if (currentJobId) {
            window.open(`/api/video/${currentJobId}`, '_blank');
        }
    });
}

async function handleGenerate(e) {
    e.preventDefault();
    
    const prompt = document.getElementById('prompt').value.trim();
    const duration = document.getElementById('duration').value;
    const dryRun = document.getElementById('dryRun').value === 'true';
    
    if (!prompt) {
        alert('Please enter a video prompt');
        return;
    }
    
    // Disable form
    generateBtn.disabled = true;
    generateBtn.querySelector('.btn-text').textContent = 'Starting...';
    
    try {
        const response = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, duration, dry_run: dryRun })
        });
        
        const data = await response.json();
        
        if (data.success) {
            currentJobId = data.job_id;
            showProgress();
            startPolling();
        } else {
            alert('Failed to start generation: ' + (data.error || 'Unknown error'));
            resetForm();
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to connect to server');
        resetForm();
    }
}

function showProgress() {
    progressCard.style.display = 'block';
    videoCard.style.display = 'none';
    
    // Reset progress UI
    updateProgressUI({
        status: 'running',
        stage: 'initializing',
        progress: 0,
        total: 0,
        message: 'Starting pipeline...'
    });
    
    // Scroll to progress
    progressCard.scrollIntoView({ behavior: 'smooth' });
}

function startPolling() {
    if (pollInterval) clearInterval(pollInterval);
    
    pollInterval = setInterval(async () => {
        try {
            const response = await fetch(`/api/status/${currentJobId}`);
            const job = await response.json();
            
            updateProgressUI(job);
            
            if (job.status === 'completed') {
                stopPolling();
                onGenerationComplete(job);
            } else if (job.status === 'failed') {
                stopPolling();
                onGenerationFailed(job);
            }
        } catch (error) {
            console.error('Polling error:', error);
        }
    }, 1000);
}

function stopPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}

function updateProgressUI(job) {
    // Update status badge
    const statusBadge = document.getElementById('statusBadge');
    const statusText = statusBadge.querySelector('.status-text');
    statusBadge.className = 'status-badge ' + job.status;
    statusText.textContent = capitalizeFirst(job.status);
    
    // Update progress stage
    document.getElementById('progressStage').textContent = formatStage(job.stage);
    
    // Update progress bar
    let progressPercent = 0;
    if (job.total > 0) {
        progressPercent = Math.round((job.progress / job.total) * 100);
    } else if (job.status === 'completed') {
        progressPercent = 100;
    }
    document.getElementById('progressBar').style.width = progressPercent + '%';
    
    // Update details
    const details = job.message || `${job.progress}/${job.total}`;
    document.getElementById('progressDetails').textContent = details;
    
    // Update stage indicators
    updateStageIndicators(job.stage, job.status);
}

function updateStageIndicators(currentStage, status) {
    const stageElements = document.querySelectorAll('.stage');
    const currentIndex = STAGES.indexOf(currentStage);
    
    stageElements.forEach((el, index) => {
        const stageName = el.dataset.stage;
        const stageIndex = STAGES.indexOf(stageName);
        
        el.classList.remove('active', 'completed');
        
        if (status === 'completed') {
            el.classList.add('completed');
        } else if (stageIndex < currentIndex) {
            el.classList.add('completed');
        } else if (stageIndex === currentIndex) {
            el.classList.add('active');
        }
    });
}

function onGenerationComplete(job) {
    resetForm();
    
    if (job.video_path) {
        showVideo(job.job_id);
    }
    
    loadPreviousVideos();
}

function onGenerationFailed(job) {
    resetForm();
    alert('Generation failed: ' + (job.error || 'Unknown error'));
}

function showVideo(jobId) {
    videoCard.style.display = 'block';
    videoSource.src = `/api/video/${jobId}`;
    videoPlayer.load();
    
    videoCard.scrollIntoView({ behavior: 'smooth' });
}

function resetForm() {
    generateBtn.disabled = false;
    generateBtn.querySelector('.btn-text').textContent = 'Generate Video';
}

async function loadPreviousVideos() {
    try {
        const response = await fetch('/api/videos');
        const data = await response.json();
        
        if (data.videos && data.videos.length > 0) {
            videosList.innerHTML = data.videos.map(video => `
                <div class="video-item" onclick="playVideo('${video.name}')">
                    <div class="video-item-info">
                        <span class="video-item-name">${video.name}</span>
                        <span class="video-item-meta">${video.size_mb} MB • ${formatDate(video.created)}</span>
                    </div>
                    <span class="video-item-play">▶️</span>
                </div>
            `).join('');
        } else {
            videosList.innerHTML = '<p class="no-videos">No videos generated yet</p>';
        }
    } catch (error) {
        console.error('Error loading videos:', error);
    }
}

function playVideo(filename) {
    videoCard.style.display = 'block';
    videoSource.src = `/video/${filename}`;
    videoPlayer.load();
    videoPlayer.play();
    
    videoCard.scrollIntoView({ behavior: 'smooth' });
}

// Utility functions
function capitalizeFirst(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

function formatStage(stage) {
    if (!stage) return 'Initializing...';
    return stage.split('_').map(capitalizeFirst).join(' ');
}

function formatDate(isoString) {
    const date = new Date(isoString);
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
