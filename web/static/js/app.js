const uploadForm = document.getElementById("upload-form");
const audioInput = document.getElementById("audio-input");
const uploadZone = document.getElementById("upload-zone");

const selectedFile = document.getElementById("selected-file");
const fileName = document.getElementById("file-name");
const removeFile = document.getElementById("remove-file");

const analyzeButton = document.getElementById("analyze-button");

const processing = document.getElementById("processing");
const processingTitle = document.getElementById("processing-title");
const processingSubtitle = document.getElementById("processing-subtitle");
const processingSteps = [...document.querySelectorAll(".processing-step")];

const errorPanel = document.getElementById("error-panel");
const errorMessage = document.getElementById("error-message");

const results = document.getElementById("results");
const speakerList = document.getElementById("speaker-list");
const transcript = document.getElementById("transcript");

const resetButton = document.getElementById("reset-button");

const audioPlayer = document.getElementById("audio-player");
const audioElement = document.getElementById("audio");
const audioFileName = document.getElementById("audio-file-name");


let selectedAudio = null;
let analysisResult = null;
let activeSpeaker = null;
let activeSegment = null;
let audioObjectURL = null;
let processingTimer = null;
let processingStepIndex = 0;


/* ==========================================================================
   Live microphone recorder
   ========================================================================== */

const uploadTab = document.getElementById("upload-tab");
const recordTab = document.getElementById("record-tab");
const uploadPanel = document.getElementById("upload-panel");
const recordPanel = document.getElementById("record-panel");

const recorder = document.getElementById("recorder");
const recordButton = document.getElementById("record-button");
const clearRecordingButton = document.getElementById("clear-recording");
const recorderStatusText = document.getElementById("recorder-status-text");
const recorderAction = document.getElementById("recorder-action");
const recorderHint = document.getElementById("recorder-hint");
const recordingTime = document.getElementById("recording-time");
const recordingWaveform = document.getElementById("recording-waveform");
const recordingPreview = document.getElementById("recording-preview");
const recordingPreviewAudio = document.getElementById("recording-preview-audio");
const recordingFileName = document.getElementById("recording-file-name");

let activeSource = "upload";
let mediaRecorder = null;
let mediaStream = null;
let audioContext = null;
let analyser = null;
let animationFrame = null;
let recordingStartedAt = null;
let recordingTimer = null;
let recordingChunks = [];
let recordingObjectURL = null;

uploadTab?.addEventListener("click", () => switchSource("upload"));
recordTab?.addEventListener("click", () => switchSource("record"));

function switchSource(source) {
    if (activeSource === source) return;

    if (isRecording()) stopRecording();

    activeSource = source;
    const isUpload = source === "upload";

    uploadTab?.classList.toggle("active", isUpload);
    recordTab?.classList.toggle("active", !isUpload);
    uploadTab?.setAttribute("aria-selected", String(isUpload));
    recordTab?.setAttribute("aria-selected", String(!isUpload));

    if (uploadPanel) {
        uploadPanel.hidden = !isUpload;
        uploadPanel.classList.toggle("active", isUpload);
    }

    if (recordPanel) {
        recordPanel.hidden = isUpload;
        recordPanel.classList.toggle("active", !isUpload);
    }

    hideError();
}

function isRecording() {
    return mediaRecorder?.state === "recording";
}

recordButton?.addEventListener("click", async () => {
    if (isRecording()) {
        stopRecording();
    } else {
        await startRecording();
    }
});

async function startRecording() {
    if (
        !navigator.mediaDevices?.getUserMedia ||
        typeof MediaRecorder === "undefined"
    ) {
        showError(
            "Live recording is not supported by this browser. "
            + "Please upload an audio file instead."
        );
        return;
    }

    try {
        hideError();

        if (selectedAudio) clearSelectedFile();

        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
            },
        });

        mediaStream = stream;

        const mimeType = getSupportedRecordingMimeType();

        mediaRecorder = mimeType
            ? new MediaRecorder(stream, { mimeType })
            : new MediaRecorder(stream);

        recordingChunks = [];

        mediaRecorder.addEventListener("dataavailable", (event) => {
            if (event.data?.size > 0) recordingChunks.push(event.data);
        });

        mediaRecorder.addEventListener("stop", finishRecording, { once: true });
        mediaRecorder.start(100);

        startLiveMeter(stream);
        startRecordingClock();

        recorder?.classList.add("is-recording");
        analyzeButton.disabled = true;

        if (recordingPreview) recordingPreview.hidden = true;
        if (clearRecordingButton) clearRecordingButton.hidden = true;

        recorderStatusText.textContent = "Recording";
        recorderAction.textContent = "Stop recording";
        recorderHint.textContent =
            "Speak naturally. The waveform follows your voice.";

        recordButton?.setAttribute("aria-label", "Stop recording");
    } catch (error) {
        console.error("Microphone access failed:", error);
        stopMicrophoneStream();

        if (error?.name === "NotAllowedError") {
            showError(
                "Microphone access was denied. Allow microphone access "
                + "in your browser and try again."
            );
        } else {
            showError(
                "Unable to access the microphone. "
                + "Please check your browser permissions."
            );
        }
    }
}

function getSupportedRecordingMimeType() {
    const candidates = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/mp4",
        "audio/ogg;codecs=opus",
        "audio/ogg",
    ];

    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function stopRecording() {
    if (!isRecording()) return;

    mediaRecorder.stop();
    stopRecordingClock();
    stopLiveMeter();

    recorder?.classList.remove("is-recording");
    recorderStatusText.textContent = "Processing recording";
    recorderAction.textContent = "Saving recording";
    recorderHint.textContent = "Preparing your audio for analysis.";
    recordButton?.setAttribute("aria-label", "Start recording");
}

function finishRecording() {
    const mimeType = mediaRecorder?.mimeType || "audio/webm";
    const blob = new Blob(recordingChunks, { type: mimeType });

    stopMicrophoneStream();
    recordingChunks = [];

    if (!blob.size) {
        resetRecorderVisuals();
        showError("No audio was captured. Please try recording again.");
        return;
    }

    const extension = getAudioExtension(mimeType);
    const filename =
        `voice-id-recording-${new Date().toISOString().replace(/[:.]/g, "-")}.${extension}`;

    selectedAudio = new File([blob], filename, {
        type: mimeType,
        lastModified: Date.now(),
    });

    fileName.textContent = filename;
    selectedFile.hidden = false;

    if (recordingObjectURL) URL.revokeObjectURL(recordingObjectURL);
    recordingObjectURL = URL.createObjectURL(blob);

    if (recordingPreviewAudio) recordingPreviewAudio.src = recordingObjectURL;
    if (recordingFileName) recordingFileName.textContent = filename;
    if (recordingPreview) recordingPreview.hidden = false;
    if (clearRecordingButton) clearRecordingButton.hidden = false;

    recorderStatusText.textContent = "Recording ready";
    recorderAction.textContent = "Ready to analyze";
    recorderHint.textContent = "Review the recording or record again.";

    analyzeButton.disabled = false;
    recorder?.classList.remove("is-recording");
}

function getAudioExtension(mimeType) {
    if (mimeType.includes("mp4")) return "m4a";
    if (mimeType.includes("ogg")) return "ogg";
    return "webm";
}

function startLiveMeter(stream) {
    stopLiveMeter();

    try {
        audioContext = new (
            window.AudioContext || window.webkitAudioContext
        )();

        analyser = audioContext.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.82;

        const source = audioContext.createMediaStreamSource(stream);
        source.connect(analyser);

        drawWaveform();
    } catch (error) {
        console.warn("Live waveform unavailable:", error);
        drawIdleWaveform();
    }
}

function drawWaveform() {
    if (!analyser || !recordingWaveform) return;

    const canvas = recordingWaveform;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(rect.width * dpr));
    const height = Math.max(1, Math.floor(rect.height * dpr));

    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }

    const context = canvas.getContext("2d");
    const data = new Uint8Array(analyser.fftSize);
    analyser.getByteTimeDomainData(data);

    context.clearRect(0, 0, width, height);
    context.beginPath();
    context.lineWidth = Math.max(1, dpr * 1.15);
    context.strokeStyle = "#050505";
    context.lineCap = "round";
    context.lineJoin = "round";

    const center = height / 2;
    const amplitude = height * 0.36;

    for (let i = 0; i < data.length; i += 2) {
        const x = (i / (data.length - 1)) * width;
        const y = center + ((data[i] - 128) / 128) * amplitude;

        if (i === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
    }

    context.stroke();
    animationFrame = requestAnimationFrame(drawWaveform);
}

function drawIdleWaveform() {
    if (!recordingWaveform) return;

    const canvas = recordingWaveform;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));

    const context = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    const center = height / 2;

    context.clearRect(0, 0, width, height);
    context.beginPath();
    context.lineWidth = Math.max(1, dpr);
    context.strokeStyle = "#d1d1d1";

    for (let x = 0; x <= width; x += Math.max(4, dpr * 4)) {
        const y = center
            + Math.sin((x / Math.max(1, width)) * Math.PI * 10) * dpr * 1.8;

        if (x === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
    }

    context.stroke();
}

function stopLiveMeter() {
    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
        animationFrame = null;
    }

    if (audioContext) {
        audioContext.close().catch(() => {});
        audioContext = null;
    }

    analyser = null;
}

window.addEventListener("resize", () => {
    if (!isRecording()) drawIdleWaveform();
});

function startRecordingClock() {
    recordingStartedAt = performance.now();
    updateRecordingClock();
    clearInterval(recordingTimer);
    recordingTimer = setInterval(updateRecordingClock, 100);
}

function updateRecordingClock() {
    if (recordingStartedAt === null) return;

    const elapsed = (performance.now() - recordingStartedAt) / 1000;
    const minutes = Math.floor(elapsed / 60);
    const seconds = Math.floor(elapsed % 60);

    if (recordingTime) {
        recordingTime.textContent =
            `${String(minutes).padStart(2, "0")}:` +
            `${String(seconds).padStart(2, "0")}`;
    }
}

function stopRecordingClock() {
    clearInterval(recordingTimer);
    recordingTimer = null;
    recordingStartedAt = null;
}

function clearRecording() {
    if (isRecording()) stopRecording();

    stopMicrophoneStream();
    stopLiveMeter();
    stopRecordingClock();

    mediaRecorder = null;
    recordingChunks = [];

    if (recordingObjectURL) {
        URL.revokeObjectURL(recordingObjectURL);
        recordingObjectURL = null;
    }

    selectedAudio = null;
    audioInput.value = "";
    selectedFile.hidden = true;
    fileName.textContent = "";

    if (recordingPreviewAudio) {
        recordingPreviewAudio.pause();
        recordingPreviewAudio.removeAttribute("src");
        recordingPreviewAudio.load();
    }

    if (recordingPreview) recordingPreview.hidden = true;
    if (clearRecordingButton) clearRecordingButton.hidden = true;

    resetRecorderVisuals();
    analyzeButton.disabled = true;
}

clearRecordingButton?.addEventListener("click", clearRecording);

function stopMicrophoneStream() {
    if (!mediaStream) return;
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
}

function resetRecorderVisuals() {
    recorder?.classList.remove("is-recording");
    recorderStatusText.textContent = "Ready to record";
    recorderAction.textContent = "Start recording";
    recorderHint.textContent = "Allow microphone access to begin.";
    recordButton?.setAttribute("aria-label", "Start recording");

    if (recordingTime) recordingTime.textContent = "00:00";

    drawIdleWaveform();
}

drawIdleWaveform();


/* ==========================================================================
   File selection
   ========================================================================== */

audioInput.addEventListener("change", () => {
    const file = audioInput.files[0];

    if (!file) {
        clearSelectedFile();
        return;
    }

    selectAudioFile(file);
});


function selectAudioFile(file) {
    selectedAudio = file;

    fileName.textContent = file.name;
    selectedFile.hidden = false;

    analyzeButton.disabled = false;
    hideError();

    results.hidden = true;
}


/* ==========================================================================
   Drag and drop
   ========================================================================== */

["dragenter", "dragover"].forEach((eventName) => {
    uploadZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        uploadZone.classList.add("dragging");
    });
});


["dragleave", "drop"].forEach((eventName) => {
    uploadZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        uploadZone.classList.remove("dragging");
    });
});


uploadZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];

    if (!file) {
        return;
    }

    selectAudioFile(file);

    /*
     * Keep the native input in sync where possible.
     * DataTransfer is supported by modern browsers.
     */
    try {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        audioInput.files = transfer.files;
    } catch {
        /* The selectedAudio state is sufficient for submission. */
    }
});


/* ==========================================================================
   Remove file
   ========================================================================== */

removeFile.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();

    clearSelectedFile();
});


function clearSelectedFile() {
    selectedAudio = null;
    audioInput.value = "";

    selectedFile.hidden = true;
    fileName.textContent = "";

    if (activeSource === "record") {
        if (recordingPreviewAudio) {
            recordingPreviewAudio.pause();
            recordingPreviewAudio.removeAttribute("src");
            recordingPreviewAudio.load();
        }

        if (recordingPreview) recordingPreview.hidden = true;
        if (clearRecordingButton) clearRecordingButton.hidden = true;
    }

    analyzeButton.disabled = true;
}


/* ==========================================================================
   Upload + analysis
   ========================================================================== */

uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!selectedAudio) {
        showError("Please select an audio file first.");
        return;
    }

    setProcessingState(true);

    const formData = new FormData();
    formData.append("audio", selectedAudio);

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            body: formData,
        });

        let data = null;

        try {
            data = await response.json();
        } catch {
            data = null;
        }

        if (response.ok && data && data.success === true) {
            analysisId = data.analysis_id || null;
            analysisResult = data.result;
            renderResults(analysisResult);
            return;
        }

        showError(getErrorMessage(response, data));
    } catch (error) {
        console.error("Analysis request failed:", error);

        showError(
            "Unable to connect to the analysis service."
        );
    } finally {
        setProcessingState(false);
    }
});


/* ==========================================================================
   Backend error messages
   ========================================================================== */

function getErrorMessage(response, data) {
    if (
        data &&
        typeof data.error === "string" &&
        data.error.trim()
    ) {
        return data.error;
    }

    switch (response.status) {
        case 400:
            return "The uploaded audio could not be processed.";

        case 413:
            return "The uploaded file is too large.";

        case 503:
            return (
                "Transcription is temporarily unavailable. "
                + "Please try the analysis again."
            );

        case 500:
            return (
                "The audio could not be analyzed. "
                + "Please try again."
            );

        default:
            return (
                "Something went wrong while analyzing "
                + "the audio. Please try again."
            );
    }
}


/* ==========================================================================
   Processing state
   ========================================================================== */

function setProcessingState(isProcessing) {
    processing.hidden = !isProcessing;

    if (isProcessing) {
        results.hidden = true;
        analyzeButton.disabled = true;
        analyzeButton.classList.add("is-loading");
        hideError();
        startProcessingAnimation();
    } else {
        analyzeButton.classList.remove("is-loading");
        analyzeButton.disabled = !selectedAudio;
        stopProcessingAnimation();
    }
}


function startProcessingAnimation() {
    processingStepIndex = 0;

    updateProcessingStep();

    clearInterval(processingTimer);

    processingTimer = setInterval(() => {
        processingStepIndex =
            (processingStepIndex + 1) % processingSteps.length;

        updateProcessingStep();
    }, 1800);
}


function updateProcessingStep() {
    const stages = [
        {
            title: "Identifying speakers",
            subtitle: "Matching voices against the known speaker profiles.",
        },
        {
            title: "Transcribing audio",
            subtitle: "Converting speech into timestamped text.",
        },
        {
            title: "Aligning conversation",
            subtitle: "Linking transcript segments to their speakers.",
        },
    ];

    const stage = stages[processingStepIndex];

    if (!stage) {
        return;
    }

    processingTitle.textContent = stage.title;
    processingSubtitle.textContent = stage.subtitle;

    processingSteps.forEach((step, index) => {
        step.classList.toggle(
            "active",
            index === processingStepIndex
        );
    });
}


function stopProcessingAnimation() {
    clearInterval(processingTimer);
    processingTimer = null;
}


/* ==========================================================================
   Error
   ========================================================================== */

function showError(message) {
    errorMessage.textContent = message;
    errorPanel.hidden = false;
    results.hidden = true;
}


function hideError() {
    errorPanel.hidden = true;
    errorMessage.textContent = "";
}


/* ==========================================================================
   Results
   ========================================================================== */

function renderResults(result) {
    hideError();

    if (
        selectedAudio &&
        audioElement &&
        audioFileName &&
        audioPlayer
    ) {
        revokeAudioObjectURL();

        audioObjectURL = URL.createObjectURL(selectedAudio);

        audioElement.src = audioObjectURL;
        audioFileName.textContent = selectedAudio.name;
        audioPlayer.hidden = false;
    }

    renderSpeakers(getSpeakers(result));
    renderTranscript(getTranscript(result));

    resetNotesState();
    switchResultsTab("transcript");

    results.hidden = false;

    requestAnimationFrame(() => {
        results.scrollIntoView({
            behavior: "smooth",
            block: "start",
        });
    });
}


/* ==========================================================================
   Result data helpers
   ========================================================================== */

function getSpeakers(result) {
    if (Array.isArray(result?.speakers)) {
        return result.speakers;
    }

    const segments = getTranscript(result);

    return [
        ...new Set(
            segments
                .map((segment) => segment.speaker)
                .filter(Boolean)
        ),
    ];
}


function getTranscript(result) {
    if (Array.isArray(result?.transcript)) {
        return result.transcript;
    }

    if (Array.isArray(result?.segments)) {
        return result.segments;
    }

    return [];
}


/* ==========================================================================
   Speakers
   ========================================================================== */

function renderSpeakers(speakers) {
    speakerList.innerHTML = "";
    activeSpeaker = null;

    if (!speakers.length) {
        return;
    }

    const allButton = document.createElement("button");

    allButton.type = "button";
    allButton.className = "speaker speaker-filter active";
    allButton.textContent = "ALL";
    allButton.dataset.speaker = "all";

    allButton.addEventListener("click", () => {
        setActiveSpeaker(null);
    });

    speakerList.appendChild(allButton);

    for (const speaker of speakers) {
        const button = document.createElement("button");

        button.type = "button";
        button.className = "speaker speaker-filter";
        button.textContent = speaker;
        button.dataset.speaker = speaker;

        button.addEventListener("click", () => {
            setActiveSpeaker(speaker);
        });

        speakerList.appendChild(button);
    }
}


function setActiveSpeaker(speaker) {
    activeSpeaker = speaker;
    activeSegment = null;

    const buttons =
        speakerList.querySelectorAll(".speaker-filter");

    buttons.forEach((button) => {
        const buttonSpeaker = button.dataset.speaker;

        const isActive =
            (speaker === null && buttonSpeaker === "all") ||
            buttonSpeaker === speaker;

        button.classList.toggle("active", isActive);
    });

    renderTranscript(getTranscript(analysisResult));
}


/* ==========================================================================
   Transcript
   ========================================================================== */

function renderTranscript(segments) {
    transcript.innerHTML = "";
    activeSegment = null;

    const visibleSegments =
        activeSpeaker === null
            ? segments
            : segments.filter(
                (segment) =>
                    segment.speaker === activeSpeaker
            );

    if (!visibleSegments.length) {
        const empty = document.createElement("p");

        empty.className = "transcript-empty";

        empty.textContent = activeSpeaker
            ? `No transcript segments found for ${activeSpeaker}.`
            : "No transcript segments were returned.";

        transcript.appendChild(empty);

        return;
    }

    visibleSegments.forEach((segment, index) => {
        const row = document.createElement("article");

        row.className = "transcript-segment";
        row.dataset.speaker =
            segment.speaker || "unknown";

        row.dataset.start = Number(segment.start) || 0;
        row.dataset.end = Number(segment.end) || 0;

        row.style.animationDelay =
            `${Math.min(index * 35, 420)}ms`;

        /*
         * Timestamp
         */
        const time = document.createElement("button");

        time.type = "button";
        time.className = "transcript-time";
        time.textContent =
            `${formatTime(segment.start)} → ${formatTime(segment.end)}`;
        time.title = "Jump to this timestamp";

        time.addEventListener("click", (event) => {
            event.stopPropagation();
            seekAudio(segment.start);
            setActiveSegment(row);
        });

        /*
         * Speaker
         */
        const speaker = document.createElement("div");

        speaker.className = "transcript-speaker";
        speaker.textContent =
            segment.speaker || "unknown";

        /*
         * Text
         */
        const text = document.createElement("div");

        text.className = "transcript-text";
        text.textContent = segment.text || "";

        /*
         * Row click
         */
        row.addEventListener("click", () => {
            seekAudio(segment.start);
            setActiveSegment(row);
        });

        row.tabIndex = 0;

        row.addEventListener("keydown", (event) => {
            if (
                event.key === "Enter" ||
                event.key === " "
            ) {
                event.preventDefault();

                seekAudio(segment.start);
                setActiveSegment(row);
            }
        });

        row.appendChild(time);
        row.appendChild(speaker);
        row.appendChild(text);

        transcript.appendChild(row);
    });
}


function setActiveSegment(row) {
    transcript
        .querySelectorAll(".transcript-segment.active")
        .forEach((segment) => {
            segment.classList.remove("active");
        });

    row.classList.add("active");
    activeSegment = row;
}


/* ==========================================================================
   Audio seeking + active transcript tracking
   ========================================================================== */

function seekAudio(seconds) {
    const value = Number(seconds);

    if (
        !audioElement ||
        !Number.isFinite(value)
    ) {
        return;
    }

    audioElement.currentTime = value;

    audioElement.play().catch(() => {
        /* Browser autoplay restrictions are harmless here. */
    });
}


audioElement?.addEventListener("timeupdate", () => {
    const currentTime = audioElement.currentTime;

    const segments =
        transcript.querySelectorAll(".transcript-segment");

    let matched = null;

    segments.forEach((row) => {
        const start = Number(row.dataset.start);
        const end = Number(row.dataset.end);

        const isActive =
            currentTime >= start &&
            currentTime < end;

        row.classList.toggle("active", isActive);

        if (isActive) {
            matched = row;
        }
    });

    activeSegment = matched;

    /*
     * Keep the active line visible without forcing scroll on every
     * timeupdate. Only scroll when playback enters a new segment.
     */
    if (
        matched &&
        matched !== lastAutoScrolledSegment
    ) {
        lastAutoScrolledSegment = matched;

        matched.scrollIntoView({
            behavior: "smooth",
            block: "nearest",
        });
    }
});


let lastAutoScrolledSegment = null;


/* ==========================================================================
   Time formatting
   ========================================================================== */

function formatTime(seconds) {
    const value = Math.max(
        0,
        Number(seconds) || 0
    );

    const minutes = Math.floor(value / 60);
    const remaining = value % 60;

    return (
        `${String(minutes).padStart(2, "0")}:` +
        `${remaining.toFixed(1).padStart(4, "0")}`
    );
}


/* ==========================================================================
   Reset
   ========================================================================== */

resetButton.addEventListener("click", () => {
    clearRecording();

    audioElement?.pause();

    audioElement?.removeAttribute("src");
    audioElement?.load();

    revokeAudioObjectURL();

    analysisResult = null;
    analysisId = null;
    notesData = null;
    notesRequestToken += 1;
    diveCache.clear();
    closeDive();
    activeSpeaker = null;
    activeSegment = null;
    lastAutoScrolledSegment = null;

    results.hidden = true;

    hideError();
    clearSelectedFile();

    window.scrollTo({
        top: 0,
        behavior: "smooth",
    });
});


function revokeAudioObjectURL() {
    if (!audioObjectURL) {
        return;
    }

    URL.revokeObjectURL(audioObjectURL);
    audioObjectURL = null;
}


/* ==========================================================================
   Initial state
   ========================================================================== */

processing.hidden = true;
results.hidden = true;
errorPanel.hidden = true;
audioPlayer.hidden = false;


/* ==========================================================================
   Result view tabs (Transcript / Notes)
   ========================================================================== */

const transcriptTab = document.getElementById("transcript-tab");
const notesTab = document.getElementById("notes-tab");
const transcriptCard = document.getElementById("transcript-card");
const notesPanel = document.getElementById("notes-panel");


function switchResultsTab(tab) {
    const isTranscript = tab === "transcript";

    transcriptTab?.classList.toggle("active", isTranscript);
    notesTab?.classList.toggle("active", !isTranscript);

    transcriptTab?.setAttribute("aria-selected", String(isTranscript));
    notesTab?.setAttribute("aria-selected", String(!isTranscript));

    if (transcriptCard) transcriptCard.hidden = !isTranscript;
    if (notesPanel) notesPanel.hidden = isTranscript;
}


transcriptTab?.addEventListener("click", () => switchResultsTab("transcript"));
notesTab?.addEventListener("click", () => switchResultsTab("notes"));


/* ==========================================================================
   Notes
   ========================================================================== */

const notesIdle = document.getElementById("notes-idle");
const notesLoading = document.getElementById("notes-loading");
const notesError = document.getElementById("notes-error");
const notesErrorMessage = document.getElementById("notes-error-message");
const notesRetryButton = document.getElementById("notes-retry-button");
const notesContent = document.getElementById("notes-content");
const generateNotesButton = document.getElementById("generate-notes-button");


let analysisId = null;
let notesData = null;
let notesRequestToken = 0;
let mermaidReady = false;
let notesDiagramCounter = 0;


generateNotesButton?.addEventListener("click", requestNotes);
notesRetryButton?.addEventListener("click", requestNotes);


function showNotesState(state) {
    const visible = {
        idle: state === "idle",
        loading: state === "loading",
        error: state === "error",
        content: state === "content",
    };

    if (notesIdle) notesIdle.hidden = !visible.idle;
    if (notesLoading) notesLoading.hidden = !visible.loading;
    if (notesError) notesError.hidden = !visible.error;
    if (notesContent) notesContent.hidden = !visible.content;
}


function resetNotesState() {
    notesRequestToken += 1;
    notesData = null;
    diveCache.clear();
    closeDive();

    if (notesContent) notesContent.innerHTML = "";

    showNotesState("idle");
}


async function requestNotes() {
    if (!analysisId) {
        notesErrorMessage.textContent =
            "No analysis is available for notes. "
            + "Please analyze the audio again.";
        showNotesState("error");
        return;
    }

    const token = ++notesRequestToken;

    showNotesState("loading");

    try {
        const response = await fetch("/api/notes", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                analysis_id: analysisId,
            }),
        });

        let data = null;

        try {
            data = await response.json();
        } catch {
            data = null;
        }

        if (token !== notesRequestToken) {
            return;
        }

        if (response.ok && data && data.success === true) {
            notesData = data.notes;
            renderNotes(notesData);
            showNotesState("content");
            return;
        }

        notesErrorMessage.textContent = getNotesErrorMessage(response, data);
        showNotesState("error");
    } catch (error) {
        if (token !== notesRequestToken) {
            return;
        }

        console.error("Notes request failed:", error);

        notesErrorMessage.textContent =
            "Unable to connect to the notes service. Please try again.";
        showNotesState("error");
    }
}


function getNotesErrorMessage(response, data) {
    if (
        data &&
        typeof data.error === "string" &&
        data.error.trim()
    ) {
        return data.error;
    }

    switch (response.status) {
        case 400:
            return "This transcript is too short to generate notes from.";

        case 404:
            return (
                "This analysis is no longer available. "
                + "Please analyze the audio again."
            );

        case 503:
            return (
                "The notes service is temporarily unavailable. "
                + "Please try again shortly."
            );

        case 500:
            return "Notes could not be generated. Please try again.";

        default:
            return (
                "Something went wrong while generating notes. "
                + "Please try again."
            );
    }
}


/* ==========================================================================
   Notes rendering
   ========================================================================== */

function notesElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) element.className = className;

    if (text !== undefined) element.textContent = text;

    return element;
}


function notesSection(labelText) {
    const section = notesElement("div", "notes-section");

    section.appendChild(
        notesElement("p", "panel-label notes-section-label", labelText)
    );

    return section;
}


function notesTimeButton(text, seconds) {
    const button = notesElement("button", "notes-time", text);

    button.type = "button";
    button.title = "Jump to this timestamp";

    button.addEventListener("click", (event) => {
        event.stopPropagation();
        seekAudio(seconds);
    });

    return button;
}


function renderNotes(notes) {
    if (!notesContent) return;

    notesContent.innerHTML = "";

    notesContent.appendChild(buildNotesHeader(notes));

    const topics = Array.isArray(notes.topics) ? notes.topics : [];
    const concepts = Array.isArray(notes.concepts) ? notes.concepts : [];
    const contributions =
        Array.isArray(notes.speaker_contributions)
            ? notes.speaker_contributions
            : [];
    const actionItems =
        Array.isArray(notes.action_items) ? notes.action_items : [];

    if (topics.length) {
        notesContent.appendChild(buildNotesTopics(topics));
    }

    if (concepts.length) {
        notesContent.appendChild(buildNotesConcepts(concepts));
    }

    if (contributions.length) {
        notesContent.appendChild(buildNotesContributions(contributions));
    }

    if (actionItems.length) {
        notesContent.appendChild(buildNotesActions(actionItems));
    }

    if (notes.diagram) {
        const section = notesSection("DIAGRAM");
        const diagramBox = notesElement("div", "notes-diagram");

        section.appendChild(diagramBox);
        notesContent.appendChild(section);

        renderNotesDiagram(notes.diagram, diagramBox, section);
    }
}


function buildNotesHeader(notes) {
    const header = notesElement("div", "notes-header");

    const top = notesElement("div", "notes-header-top");
    top.appendChild(notesElement("p", "panel-label", "NOTES"));

    if (analysisId) {
        const exportButton = notesElement("a", "notes-export-button", "Export .md");

        exportButton.href = `/api/notes/${encodeURIComponent(analysisId)}/export`;
        exportButton.setAttribute("download", "");

        top.appendChild(exportButton);
    }

    header.appendChild(top);

    const titleRow = notesElement("div", "notes-title-row");
    titleRow.appendChild(
        notesElement("h3", "notes-title", notes.title || "Session notes")
    );

    if (notes.mode) {
        titleRow.appendChild(notesElement("span", "notes-mode", notes.mode));
    }

    header.appendChild(titleRow);

    if (notes.tldr) {
        header.appendChild(notesElement("p", "notes-tldr", notes.tldr));
    }

    return header;
}


function buildNotesTopics(topics) {
    const section = notesSection("TOPIC TIMELINE");

    for (const topic of topics) {
        const row = notesElement("article", "notes-topic");

        const time = notesTimeButton(
            `${formatTime(topic.start)} → ${formatTime(topic.end)}`,
            topic.start
        );

        const body = notesElement("div", "notes-topic-body");

        body.appendChild(
            notesElement("h4", "notes-topic-name", topic.name || "Untitled topic")
        );

        if (topic.summary) {
            body.appendChild(
                notesElement("p", "notes-topic-summary", topic.summary)
            );
        }

        const points =
            Array.isArray(topic.key_points)
                ? topic.key_points.filter(Boolean)
                : [];

        if (points.length) {
            const list = notesElement("ul", "notes-points");

            for (const point of points) {
                list.appendChild(notesElement("li", null, point));
            }

            body.appendChild(list);
        }

        const diveButton = notesElement("button", "notes-dive-button", "Deep Dive");

        diveButton.type = "button";
        diveButton.addEventListener("click", (event) => {
            event.stopPropagation();
            openDeepDive(topic);
        });

        body.appendChild(diveButton);

        const diagrams = Array.isArray(topic.diagrams) ? topic.diagrams : [];

        for (const diagram of diagrams) {
            if (!diagram?.mermaid) continue;

            const box = notesElement("div", "notes-diagram notes-topic-diagram");

            if (diagram.title) {
                box.appendChild(
                    notesElement("p", "notes-diagram-title", diagram.title)
                );
            }

            const holder = notesElement("div", "notes-diagram-holder");

            box.appendChild(holder);
            body.appendChild(box);

            renderNotesDiagram(diagram.mermaid, holder, box);
        }

        row.appendChild(time);
        row.appendChild(body);

        row.addEventListener("click", () => seekAudio(topic.start));

        row.tabIndex = 0;

        row.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                seekAudio(topic.start);
            }
        });

        section.appendChild(row);
    }

    return section;
}


function buildNotesConcepts(concepts) {
    const section = notesSection("KEY CONCEPTS");

    for (const concept of concepts) {
        const row = notesElement("div", "notes-concept");

        row.appendChild(
            notesElement("div", "notes-concept-term", concept.term || "")
        );

        const body = notesElement("div", "notes-concept-body");

        if (concept.definition) {
            body.appendChild(
                notesElement("p", "notes-concept-definition", concept.definition)
            );
        }

        const stamps = Array.isArray(concept.timestamps) ? concept.timestamps : [];

        if (stamps.length) {
            const stampRow = notesElement("div", "notes-concept-stamps");

            for (const stamp of stamps) {
                stampRow.appendChild(
                    notesTimeButton(formatTime(stamp), stamp)
                );
            }

            body.appendChild(stampRow);
        }

        row.appendChild(body);
        section.appendChild(row);
    }

    return section;
}


function buildNotesContributions(contributions) {
    const section = notesSection("SPEAKER CONTRIBUTIONS");

    for (const contribution of contributions) {
        const row = notesElement("div", "notes-contribution");

        row.dataset.speaker = contribution.speaker || "unknown";

        row.appendChild(
            notesElement(
                "p",
                "notes-contribution-speaker",
                contribution.speaker || "unknown"
            )
        );

        const points =
            Array.isArray(contribution.points)
                ? contribution.points.filter(Boolean)
                : [];

        if (points.length) {
            const list = notesElement("ul", "notes-points");

            for (const point of points) {
                list.appendChild(notesElement("li", null, point));
            }

            row.appendChild(list);
        }

        section.appendChild(row);
    }

    return section;
}


function buildNotesActions(actionItems) {
    const section = notesSection("ACTION ITEMS");

    for (const item of actionItems) {
        const row = notesElement("label", "notes-action");

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";

        row.appendChild(checkbox);
        row.appendChild(
            notesElement("span", "notes-action-task", item.task || "")
        );

        if (item.owner) {
            row.appendChild(
                notesElement("span", "notes-action-owner", item.owner)
            );
        }

        if (item.timestamp !== null && item.timestamp !== undefined) {
            row.appendChild(
                notesTimeButton(formatTime(item.timestamp), item.timestamp)
            );
        }

        section.appendChild(row);
    }

    return section;
}


/* ==========================================================================
   Notes diagram (Mermaid)
   ========================================================================== */

async function renderNotesDiagram(definition, container, section) {
    const mermaid = window.mermaid;

    if (!mermaid || typeof mermaid.render !== "function") {
        section.remove();
        return;
    }

    if (!mermaidReady) {
        mermaid.initialize({
            startOnLoad: false,
            theme: "neutral",
            fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
        });

        mermaidReady = true;
    }

    const renderId = `notes-diagram-${Date.now()}-${notesDiagramCounter++}`;

    /*
     * 1. Syntax-check BEFORE rendering.
     * parse() fails without touching the DOM, so a broken diagram
     * never leaves mermaid's error bomb on the page.
     */
    if (typeof mermaid.parse === "function") {
        try {
            const valid = await mermaid.parse(definition, {
                suppressErrors: true,
            });

            if (!valid) {
                console.warn("Diagram failed syntax check, hiding it.");
                section.remove();
                return;
            }
        } catch (error) {
            console.warn("Diagram syntax check failed:", error);
            section.remove();
            return;
        }
    }

    /*
     * 2. Render. If this still fails, sweep the temporary element
     * mermaid leaves behind (its id is "d" + renderId).
     */
    try {
        const { svg } = await mermaid.render(renderId, definition);

        container.innerHTML = svg;
    } catch (error) {
        console.warn("Diagram rendering failed:", error);

        section.remove();

        document
            .getElementById(`d${renderId}`)
            ?.remove();
    }
}


/* ==========================================================================
   Deep dive canvas
   ========================================================================== */

const diveOverlay = document.getElementById("dive-overlay");
const diveViewport = document.getElementById("dive-viewport");
const diveWorld = document.getElementById("dive-world");
const diveCards = document.getElementById("dive-cards");
const diveInk = document.getElementById("dive-ink");
const diveTitle = document.getElementById("dive-title");
const diveLoading = document.getElementById("dive-loading");
const diveError = document.getElementById("dive-error");
const diveErrorMessage = document.getElementById("dive-error-message");
const diveRetryButton = document.getElementById("dive-retry-button");
const divePenToggle = document.getElementById("dive-pen-toggle");
const diveClearInk = document.getElementById("dive-clear-ink");
const diveResetLayout = document.getElementById("dive-reset-layout");
const diveCloseButton = document.getElementById("dive-close");
const diveZoomIn = document.getElementById("dive-zoom-in");
const diveZoomOut = document.getElementById("dive-zoom-out");

/*
 * World size. Must match .dive-world width/height in style.css.
 */
const DIVE_WORLD_WIDTH = 4200;
const DIVE_WORLD_HEIGHT = 2800;

let diveOpen = false;
let divePanX = 60;
let divePanY = 60;
let diveZoom = 1;
let divePenActive = false;
let diveCurrentTopic = null;
let diveLastData = null;
let diveCache = new Map();
let diveRequestToken = 0;

let diveInkDrawing = false;
let diveLastInkPoint = null;


diveCloseButton?.addEventListener("click", closeDive);
divePenToggle?.addEventListener("click", () => setDivePen(!divePenActive));

diveClearInk?.addEventListener("click", () => {
    diveInk
        ?.getContext("2d")
        .clearRect(0, 0, DIVE_WORLD_WIDTH, DIVE_WORLD_HEIGHT);
});

diveResetLayout?.addEventListener("click", () => {
    if (diveLastData) buildDiveLayout(diveLastData);
});

diveZoomIn?.addEventListener("click", () => diveZoomBy(1.2));
diveZoomOut?.addEventListener("click", () => diveZoomBy(1 / 1.2));

diveRetryButton?.addEventListener("click", () => {
    if (diveCurrentTopic) openDeepDive(diveCurrentTopic);
});

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && diveOverlay && !diveOverlay.hidden) {
        closeDive();
    }
});

diveViewport?.addEventListener("wheel", onDiveWheel, { passive: false });
diveViewport?.addEventListener("pointerdown", onDivePointerDown);

diveInk?.addEventListener("pointerdown", onDiveInkDown);
diveInk?.addEventListener("pointermove", onDiveInkMove);
diveInk?.addEventListener("pointerup", onDiveInkUp);
diveInk?.addEventListener("pointercancel", onDiveInkUp);

initDiveInk();


function initDiveInk() {
    if (!diveInk) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);

    diveInk.width = DIVE_WORLD_WIDTH * dpr;
    diveInk.height = DIVE_WORLD_HEIGHT * dpr;
    diveInk.style.width = `${DIVE_WORLD_WIDTH}px`;
    diveInk.style.height = `${DIVE_WORLD_HEIGHT}px`;

    diveInk.getContext("2d").scale(dpr, dpr);
}


function openDeepDive(topic) {
    if (!diveOverlay) return;

    diveCurrentTopic = topic;

    diveOverlay.hidden = false;
    diveOpen = true;
    document.body.classList.add("dive-locked");
    setDivePen(false);

    diveTitle.textContent =
        `Deep Dive — ${topic.name || "Topic"}`;

    setAssistantTopic(topic);
    syncDivePlayback();
    syncAssistantAvailability();

    const key = `${topic.name || ""}::${Number(topic.start || 0).toFixed(2)}`;

    if (diveCache.has(key)) {
        renderDive(diveCache.get(key));
        return;
    }

    if (!analysisId) {
        showDiveError("No analysis is available. Please analyze the audio again.");
        return;
    }

    requestDeepDive(topic, key);
}


async function requestDeepDive(topic, key) {
    const token = ++diveRequestToken;

    showDiveLoading();

    try {
        const response = await fetch("/api/deepdive", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                analysis_id: analysisId,
                name: topic.name,
                start: topic.start,
            }),
        });

        let data = null;

        try {
            data = await response.json();
        } catch {
            data = null;
        }

        if (token !== diveRequestToken) {
            return;
        }

        if (response.ok && data && data.success === true) {
            diveCache.set(key, data.deep_dive);
            renderDive(data.deep_dive);
            return;
        }

        showDiveError(getDiveErrorMessage(response, data));
    } catch (error) {
        if (token !== diveRequestToken) {
            return;
        }

        console.error("Deep dive request failed:", error);

        showDiveError(
            "Unable to connect to the deep dive service. Please try again."
        );
    }
}


function showDiveLoading() {
    if (diveLoading) diveLoading.hidden = false;
    if (diveError) diveError.hidden = true;
    if (diveCards) diveCards.innerHTML = "";
}


function showDiveError(message) {
    if (diveLoading) diveLoading.hidden = true;
    if (diveError) diveError.hidden = false;
    if (diveErrorMessage) diveErrorMessage.textContent = message;
}


function renderDive(dive) {
    if (diveLoading) diveLoading.hidden = true;
    if (diveError) diveError.hidden = true;

    diveLastData = dive;

    clearDiveInk();
    buildDiveLayout(dive);

    divePanX = 60;
    divePanY = 60;
    diveZoom = 1;
    applyDiveTransform();
}


function getDiveErrorMessage(response, data) {
    if (
        data &&
        typeof data.error === "string" &&
        data.error.trim()
    ) {
        return data.error;
    }

    switch (response.status) {
        case 400:
            return (
                "This topic doesn't have enough transcript content "
                + "for a deep dive."
            );

        case 404:
            return (
                "This topic or analysis is no longer available. "
                + "Please analyze the audio again."
            );

        case 503:
            return (
                "The deep dive service is temporarily unavailable. "
                + "Please try again shortly."
            );

        case 500:
            return "The deep dive could not be generated. Please try again.";

        default:
            return (
                "Something went wrong while generating the deep dive. "
                + "Please try again."
            );
    }
}


function closeDive() {
    diveRequestToken += 1;
    diveOpen = false;
    diveCurrentTopic = null;

    if (diveOverlay) diveOverlay.hidden = true;

    document.body.classList.remove("dive-locked");
    setDivePen(false);

    closeAssistant();
}


function setDivePen(active) {
    divePenActive = active;

    divePenToggle?.classList.toggle("active", active);
    diveWorld?.classList.toggle("pen-active", active);
}


function clearDiveInk() {
    diveInk
        ?.getContext("2d")
        .clearRect(0, 0, DIVE_WORLD_WIDTH, DIVE_WORLD_HEIGHT);
}


/* --------------------------------------------------------------------------
   Deep dive layout + cards
   -------------------------------------------------------------------------- */

function buildDiveLayout(dive) {
    if (!diveCards) return;

    diveCards.innerHTML = "";

    const columns = [
        { x: 40, y: 40, w: 400 },
        { x: 480, y: 40, w: 400 },
        { x: 920, y: 40, w: 400 },
        { x: 1360, y: 40, w: 460 },
    ];

    const place = (column, build) => {
        const card = build(column.w);

        card.style.left = `${column.x}px`;
        card.style.top = `${column.y}px`;
        card.style.width = `${column.w}px`;

        diveCards.appendChild(card);

        column.y += card.offsetHeight + 36;
    };

    place(columns[0], (w) => buildDiveOverviewCard(dive, w));

    const sections = Array.isArray(dive.sections) ? dive.sections : [];

    sections
        .slice(0, 2)
        .forEach((section) => place(columns[1], (w) => buildDiveSectionCard(section, w)));

    sections
        .slice(2)
        .forEach((section) => place(columns[2], (w) => buildDiveSectionCard(section, w)));

    const connections =
        Array.isArray(dive.connections_to_lecture)
            ? dive.connections_to_lecture
            : [];

    if (connections.length) {
        place(columns[1], (w) => buildDiveConnectionsCard(connections, w));
    }

    const questions =
        Array.isArray(dive.further_questions) ? dive.further_questions : [];

    if (questions.length) {
        place(columns[2], (w) => buildDiveQuestionsCard(questions, w));
    }

    const diagrams = Array.isArray(dive.diagrams) ? dive.diagrams : [];

    diagrams.forEach((diagram) => place(columns[3], (w) => buildDiveDiagramCard(diagram, w)));

    const references =
        Array.isArray(dive.references) ? dive.references : [];

    if (references.length) {
        place(columns[3], (w) => buildDiveReferencesCard(references, w));
    }
}


function buildDiveOverviewCard(dive, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("p", "panel-label", "OVERVIEW"));
    card.appendChild(notesElement("h4", null, dive.title || "Deep dive"));

    if (dive.overview) {
        card.appendChild(notesElement("p", null, dive.overview));
    }

    return card;
}


function buildDiveSectionCard(section, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("h4", null, section.heading || ""));

    if (section.body) {
        card.appendChild(notesElement("p", null, section.body));
    }

    return card;
}


function buildDiveDiagramCard(diagram, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("p", "panel-label", "DIAGRAM"));

    if (diagram.title) {
        card.appendChild(notesElement("h4", null, diagram.title));
    }

    const holder = notesElement("div", "notes-diagram-holder");

    card.appendChild(holder);

    renderNotesDiagram(diagram.mermaid || "", holder, card);

    return card;
}


function buildDiveConnectionsCard(connections, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("p", "panel-label", "FROM THE RECORDING"));

    for (const connection of connections) {
        const row = notesElement("div", "dive-connection");

        row.appendChild(notesElement("p", null, connection.text || ""));

        if (
            connection.timestamp !== null &&
            connection.timestamp !== undefined
        ) {
            const time = notesTimeButton(
                formatTime(connection.timestamp),
                connection.timestamp
            );

            time.addEventListener("click", () => closeDive());

            row.appendChild(time);
        }

        card.appendChild(row);
    }

    return card;
}


function buildDiveReferencesCard(references, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("p", "panel-label", "REFERENCES"));

    for (const reference of references) {
        const row = notesElement("div", "dive-ref");

        const nameRow = notesElement("p", "dive-ref-name", reference.name || "");
        card.appendChild(nameRow);

        if (reference.why) {
            card.appendChild(notesElement("p", null, reference.why));
        }

        if (reference.search_query) {
            const link = notesElement(
                "a",
                "dive-ref-link",
                "Search ↗"
            );

            link.href =
                "https://www.google.com/search?q="
                + encodeURIComponent(reference.search_query);
            link.target = "_blank";
            link.rel = "noopener";

            row.appendChild(link);
        }

        card.appendChild(row);
    }

    return card;
}


function buildDiveQuestionsCard(questions, width) {
    const card = notesElement("div", "dive-card");

    card.dataset.diveWidth = width;

    card.appendChild(notesElement("p", "panel-label", "EXPLORE FURTHER"));

    const list = notesElement("ul", "notes-points");

    for (const question of questions) {
        list.appendChild(notesElement("li", null, question));
    }

    card.appendChild(list);

    return card;
}


/* --------------------------------------------------------------------------
   Pan / zoom / drag
   -------------------------------------------------------------------------- */

function applyDiveTransform() {
    if (!diveWorld) return;

    diveWorld.style.transform =
        `translate(${divePanX}px, ${divePanY}px) scale(${diveZoom})`;
}


function diveZoomBy(factor) {
    if (!diveViewport) return;

    const rect = diveViewport.getBoundingClientRect();
    const sx = rect.width / 2;
    const sy = rect.height / 2;

    const wx = (sx - divePanX) / diveZoom;
    const wy = (sy - divePanY) / diveZoom;

    diveZoom = Math.min(2.5, Math.max(0.35, diveZoom * factor));

    divePanX = sx - wx * diveZoom;
    divePanY = sy - wy * diveZoom;

    applyDiveTransform();
}


function onDiveWheel(event) {
    if (!diveOpen) return;

    event.preventDefault();

    const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;

    const rect = diveViewport.getBoundingClientRect();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;

    const wx = (sx - divePanX) / diveZoom;
    const wy = (sy - divePanY) / diveZoom;

    diveZoom = Math.min(2.5, Math.max(0.35, diveZoom * factor));

    divePanX = sx - wx * diveZoom;
    divePanY = sy - wy * diveZoom;

    applyDiveTransform();
}


function onDivePointerDown(event) {
    if (!diveOpen || divePenActive) return;

    const card = event.target.closest(".dive-card");

    if (card) {
        startDiveCardDrag(event, card);
        return;
    }

    if (event.target.closest(".dive-state")) return;

    startDivePan(event);
}


function startDivePan(event) {
    const startX = event.clientX;
    const startY = event.clientY;
    const originX = divePanX;
    const originY = divePanY;

    diveViewport.setPointerCapture(event.pointerId);

    const move = (moveEvent) => {
        divePanX = originX + (moveEvent.clientX - startX);
        divePanY = originY + (moveEvent.clientY - startY);
        applyDiveTransform();
    };

    const up = () => {
        diveViewport.removeEventListener("pointermove", move);
        diveViewport.removeEventListener("pointerup", up);
        diveViewport.removeEventListener("pointercancel", up);
    };

    diveViewport.addEventListener("pointermove", move);
    diveViewport.addEventListener("pointerup", up);
    diveViewport.addEventListener("pointercancel", up);
}


function startDiveCardDrag(event, card) {
    if (event.target.closest("button, a, input, textarea")) return;

    event.stopPropagation();

    const startX = event.clientX;
    const startY = event.clientY;
    const originX = parseFloat(card.style.left) || 0;
    const originY = parseFloat(card.style.top) || 0;

    card.setPointerCapture(event.pointerId);
    card.classList.add("dragging");

    const move = (moveEvent) => {
        card.style.left =
            `${originX + (moveEvent.clientX - startX) / diveZoom}px`;
        card.style.top =
            `${originY + (moveEvent.clientY - startY) / diveZoom}px`;
    };

    const up = () => {
        card.classList.remove("dragging");
        card.removeEventListener("pointermove", move);
        card.removeEventListener("pointerup", up);
        card.removeEventListener("pointercancel", up);
    };

    card.addEventListener("pointermove", move);
    card.addEventListener("pointerup", up);
    card.addEventListener("pointercancel", up);
}


/* --------------------------------------------------------------------------
   Pen layer
   -------------------------------------------------------------------------- */

function diveEventToWorld(event) {
    const rect = diveViewport.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left - divePanX) / diveZoom,
        y: (event.clientY - rect.top - divePanY) / diveZoom,
    };
}


function onDiveInkDown(event) {
    if (!divePenActive) return;

    event.preventDefault();

    diveInk.setPointerCapture(event.pointerId);
    diveInkDrawing = true;

    diveLastInkPoint = diveEventToWorld(event);

    const context = diveInk.getContext("2d");

    context.fillStyle = "#050505";
    context.beginPath();
    context.arc(
        diveLastInkPoint.x,
        diveLastInkPoint.y,
        1.4,
        0,
        Math.PI * 2
    );
    context.fill();
}


function onDiveInkMove(event) {
    if (!diveInkDrawing || !diveLastInkPoint) return;

    const points =
        event.getCoalescedEvents
            ? event.getCoalescedEvents()
            : [event];

    const context = diveInk.getContext("2d");

    context.strokeStyle = "#050505";
    context.lineWidth = 2.6;
    context.lineCap = "round";
    context.lineJoin = "round";

    context.beginPath();
    context.moveTo(diveLastInkPoint.x, diveLastInkPoint.y);

    for (const point of points) {
        const world = diveEventToWorld(point);

        context.lineTo(world.x, world.y);

        diveLastInkPoint = world;
    }

    context.stroke();
}


function onDiveInkUp() {
    diveInkDrawing = false;
    diveLastInkPoint = null;
}


/* ==========================================================================
   Recording assistant (voice-to-voice)
   ========================================================================== */

const divePlayToggle = document.getElementById("dive-play-toggle");
const diveTime = document.getElementById("dive-time");
const diveSeek = document.getElementById("dive-seek");
const diveAiMic = document.getElementById("dive-ai-mic");
const diveAiToggle = document.getElementById("dive-ai-toggle");

const assistantPanel = document.getElementById("assistant-panel");
const assistantTitle = document.getElementById("assistant-title");
const assistantLog = document.getElementById("assistant-log");
const assistantEmpty = document.getElementById("assistant-empty");
const assistantStatus = document.getElementById("assistant-status");
const assistantStatusText = document.getElementById("assistant-status-text");
const assistantForm = document.getElementById("assistant-form");
const assistantInput = document.getElementById("assistant-input");
const assistantMic = document.getElementById("assistant-mic");
const assistantSend = document.getElementById("assistant-send");
const assistantStop = document.getElementById("assistant-stop");
const assistantClose = document.getElementById("assistant-close");

let assistantHistory = [];
let assistantBusy = false;
let assistantOpen = false;

let assistantAudio = null;
let assistantAudioURL = null;
let assistantAudioContext = null;
let assistantAudioGain = null;
let assistantAudioSources = new Set();
let assistantNextStartTime = 0;
let assistantRequestToken = 0;
let assistantAbortController = null;

let assistantSpeechQueue = [];
let assistantSpeechActive = false;
let assistantSpeechStreamDone = true;
let assistantSpeechGeneration = 0;
let assistantBrowserSpeaking = false;
let assistantTtsInFlight = 0;

const assistantTtsPrefetchLimit = 2;

let assistantLive = false;
let assistantLiveStream = null;
let assistantLiveContext = null;
let assistantLiveSource = null;
let assistantLiveAnalyser = null;
let assistantLiveTimer = null;
let assistantLiveRecorder = null;
let assistantLiveChunks = [];
let assistantLiveSpeechMs = 0;
let assistantLiveSilenceMs = 0;
let assistantLiveHasSpeech = false;
let assistantLiveTtsStartedAt = 0;
let assistantLiveProcessing = false;

const ASSISTANT_VAD = {
    speechThreshold: 0.018,
    speakingThreshold: 0.06,
    minSpeechMs: 140,
    earlySpeechMs: 80,
    bargeInMinMs: 350,
    silenceMs: 900,
    frameMs: 50,
    bargeInGraceMs: 300,
};


/* --------------------------------------------------------------------------
   Top-bar playback controls
   -------------------------------------------------------------------------- */

function assistantHasAudio() {
    if (!audioElement || !audioElement.src) return false;

    if (Number.isFinite(audioElement.duration)) {
        return audioElement.duration > 0;
    }

    return audioElement.readyState >= 1;
}


function formatClock(seconds) {
    const value = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(value / 60);
    const secs = Math.floor(value % 60);

    return (
        `${String(minutes).padStart(2, "0")}:` +
        `${String(secs).padStart(2, "0")}`
    );
}


function syncDivePlayback() {
    const hasAudio = assistantHasAudio();
    const duration = hasAudio && Number.isFinite(audioElement.duration)
        ? audioElement.duration
        : 0;
    const current = hasAudio ? audioElement.currentTime : 0;
    const playing = hasAudio && !audioElement.paused;

    if (divePlayToggle) {
        divePlayToggle.disabled = !hasAudio;
        divePlayToggle.classList.toggle("is-playing", playing);
        divePlayToggle.setAttribute(
            "aria-label",
            playing ? "Pause recording" : "Play recording"
        );
    }

    if (diveTime) {
        diveTime.textContent =
            `${formatClock(current)} / ${formatClock(duration)}`;
    }

    if (diveSeek) {
        diveSeek.disabled = !hasAudio || !duration;
        diveSeek.max = String(duration || 0);

        if (document.activeElement !== diveSeek) {
            diveSeek.value = String(current);
        }
    }
}


function toggleDivePlayback() {
    if (!assistantHasAudio()) return;

    if (audioElement.paused) {
        interruptAssistantAnswer();
        audioElement.play().catch(() => {});
    } else {
        audioElement.pause();
    }
}


divePlayToggle?.addEventListener("click", toggleDivePlayback);

diveSeek?.addEventListener("input", () => {
    if (!assistantHasAudio()) return;
    audioElement.currentTime = Number(diveSeek.value) || 0;
});

["loadedmetadata", "durationchange", "timeupdate", "play", "pause", "ended", "emptied"]
    .forEach((eventName) => {
        audioElement?.addEventListener(eventName, syncDivePlayback);
    });


/* --------------------------------------------------------------------------
   Panel state
   -------------------------------------------------------------------------- */

function setAssistantStatus(text) {
    if (!assistantStatus) return;

    if (!text) {
        assistantStatus.hidden = true;
        return;
    }

    assistantStatus.hidden = false;

    if (assistantStatusText) {
        assistantStatusText.textContent = text;
    }
}


function setAssistantTopic(topic) {
    if (!assistantTitle) return;

    const name = String(topic?.name || "").trim();

    assistantTitle.textContent = name
        ? `Ask about “${name}”`
        : "Ask about this recording";
}


function assistantTopicContext() {
    if (!diveCurrentTopic) return null;

    const name = String(diveCurrentTopic.name || "").trim();

    if (!name) return null;

    return {
        name,
        start: Number(diveCurrentTopic.start) || 0,
        end: Number(diveCurrentTopic.end) || 0,
        summary: String(diveCurrentTopic.summary || ""),
    };
}


function syncAssistantAvailability() {
    const ready = Boolean(analysisId);

    if (diveAiMic) diveAiMic.disabled = !ready;
    if (assistantMic) assistantMic.disabled = !ready;
    if (assistantInput) assistantInput.disabled = !ready;

    if (assistantSend) {
        assistantSend.disabled = !ready || assistantBusy;
    }
}


function openAssistant() {
    if (!assistantPanel) return;

    assistantPanel.hidden = false;
    assistantOpen = true;

    diveAiToggle?.classList.add("active");
    diveAiToggle?.setAttribute("aria-expanded", "true");

    setAssistantTopic(diveCurrentTopic);
    syncAssistantAvailability();

    requestAnimationFrame(() => assistantInput?.focus());
}


function closeAssistant() {
    if (!assistantPanel) return;

    assistantPanel.hidden = true;
    assistantOpen = false;

    diveAiToggle?.classList.remove("active");
    diveAiToggle?.setAttribute("aria-expanded", "false");

    assistantRequestToken += 1;
    assistantBusy = false;

    if (assistantAbortController) {
        assistantAbortController.abort();
        assistantAbortController = null;
    }

    if (assistantSend) assistantSend.disabled = false;

    stopAssistantLive();
    stopAssistantSpeech();
    setAssistantStatus(null);
}


function toggleAssistant() {
    if (assistantOpen) {
        closeAssistant();
    } else {
        openAssistant();
    }
}


function resetAssistant() {
    assistantRequestToken += 1;
    assistantHistory = [];
    assistantBusy = false;

    if (assistantAbortController) {
        assistantAbortController.abort();
        assistantAbortController = null;
    }

    stopAssistantLive();
    stopAssistantSpeech();

    assistantLog
        ?.querySelectorAll(".assistant-message")
        .forEach((element) => element.remove());

    if (assistantEmpty) assistantEmpty.hidden = false;
    if (assistantInput) assistantInput.value = "";
    if (assistantSend) assistantSend.disabled = false;

    setAssistantStatus(null);
    closeAssistant();
    syncAssistantAvailability();
}


/* --------------------------------------------------------------------------
   Messages
   -------------------------------------------------------------------------- */

function assistantAppendMessage(role, text) {
    if (assistantEmpty) assistantEmpty.hidden = true;

    const message = document.createElement("div");
    message.className = `assistant-message assistant-message-${role}`;

    const bubble = document.createElement("div");
    bubble.className = "assistant-bubble";
    bubble.textContent = text;

    message.appendChild(bubble);
    assistantLog?.appendChild(message);

    if (assistantLog) {
        assistantLog.scrollTop = assistantLog.scrollHeight;
    }

    return message;
}


function assistantRenderNotice(message, text) {
    if (!message || !text) return message;

    let notice = message.querySelector(".assistant-notice");

    if (!notice) {
        notice = document.createElement("div");
        notice.className = "assistant-notice";
        message.insertBefore(notice, message.firstChild);
    }

    notice.textContent = text;

    return message;
}


function assistantRenderCitations(message, citations) {
    if (!message || !Array.isArray(citations) || !citations.length) {
        return message;
    }

    const sources = document.createElement("div");
    sources.className = "assistant-citations";

    const label = document.createElement("span");
    label.className = "assistant-citations-label";
    label.textContent = "Sources";
    sources.appendChild(label);

    citations.slice(0, 5).forEach((citation) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "assistant-citation";
        chip.textContent =
            `${formatClock(citation.start)} · ${citation.speaker || "speaker"}`;
        chip.title = citation.text || "";

        chip.addEventListener("click", () => {
            interruptAssistantAnswer();
            seekAudio(citation.start);
            syncDivePlayback();
        });

        sources.appendChild(chip);
    });

    message.appendChild(sources);

    if (assistantLog) {
        assistantLog.scrollTop = assistantLog.scrollHeight;
    }

    return message;
}


function assistantAppendAnswer(answer, citations, notice) {
    const message = assistantAppendMessage("assistant", answer);

    if (notice) {
        assistantRenderNotice(message, notice);
    }

    return assistantRenderCitations(message, citations);
}


function assistantAppendError(text) {
    assistantAppendMessage("error", text);
}


/* --------------------------------------------------------------------------
   Asking
   -------------------------------------------------------------------------- */

async function askAssistant(question) {
    const text = String(question || "").trim();

    if (!text) return;

    if (!analysisId) {
        openAssistant();
        assistantAppendError(
            "No analysis is available. Please analyze the audio again."
        );
        return;
    }

    if (assistantAbortController) {
        assistantAbortController.abort();
    }

    const controller = new AbortController();
    assistantAbortController = controller;

    openAssistant();
    stopAssistantSpeech();
    assistantTtsDisabled = false;
    assistantSpeechStreamDone = false;

    const token = ++assistantRequestToken;
    const history = assistantHistory.slice(-6);

    assistantBusy = true;
    if (assistantSend) assistantSend.disabled = true;
    if (assistantInput) assistantInput.value = "";
    syncAssistantStopButton();

    assistantAppendMessage("user", text);
    assistantHistory.push({ role: "user", content: text });
    if (assistantHistory.length > 20) {
        assistantHistory = assistantHistory.slice(-20);
    }

    setAssistantStatus("Thinking…");

    let answer = "";
    let citations = [];
    let notice = "";
    let speechQueued = false;
    let assistantMessage = null;
    let bubble = null;

    try {
        const response = await fetch("/api/assistant/ask_stream", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                analysis_id: analysisId,
                question: text,
                topic: assistantTopicContext(),
                history,
            }),
            signal: controller.signal,
        });

        if (!response.ok || !response.body) {
            let detail = "";

            try {
                const data = await response.json();
                detail = data?.error || "";
            } catch {
                /* ignore */
            }

            if (token !== assistantRequestToken) return;

            assistantAppendError(
                detail
                || "The assistant could not answer that question."
            );
            setAssistantStatus(null);
            return;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            if (token !== assistantRequestToken) {
                try {
                    reader.cancel();
                } catch {
                    /* ignore */
                }
                return;
            }

            buffer += decoder.decode(value, { stream: true });

            let newline = buffer.indexOf("\n");

            while (newline >= 0) {
                const line = buffer.slice(0, newline).trim();
                buffer = buffer.slice(newline + 1);
                newline = buffer.indexOf("\n");

                if (!line) continue;

                let event = null;

                try {
                    event = JSON.parse(line);
                } catch {
                    continue;
                }

                if (token !== assistantRequestToken) return;

                if (event.type === "citations") {
                    citations = Array.isArray(event.citations)
                        ? event.citations
                        : [];
                } else if (event.type === "notice") {
                    notice = String(event.message || "").trim();

                    if (notice && assistantMessage) {
                        assistantRenderNotice(assistantMessage, notice);
                    }
                } else if (event.type === "token") {
                    const chunk = String(event.text || "");

                    if (!chunk) continue;

                    answer += chunk;

                    if (!assistantMessage) {
                        assistantMessage = assistantAppendMessage(
                            "assistant",
                            ""
                        );
                        bubble = assistantMessage.querySelector(
                            ".assistant-bubble"
                        );

                        if (notice) {
                            assistantRenderNotice(assistantMessage, notice);
                        }

                        setAssistantStatus(null);
                    }

                    if (bubble) {
                        bubble.textContent += chunk;
                        if (assistantLog) {
                            assistantLog.scrollTop = assistantLog.scrollHeight;
                        }
                    }
                } else if (event.type === "sentence") {
                    const sentence = String(event.text || "").trim();

                    if (sentence) {
                        speechQueued = true;
                        enqueueAssistantSpeech(sentence);
                    }
                } else if (event.type === "error") {
                    assistantAppendError(
                        String(event.message || "The assistant could not answer.")
                    );
                    setAssistantStatus(null);
                } else if (event.type === "done") {
                    if (event.answer) {
                        answer = String(event.answer);
                    }
                }
            }
        }

        if (token !== assistantRequestToken) return;

        answer = answer.trim();

        if (!answer) {
            assistantAppendError("The assistant returned an empty answer.");
            setAssistantStatus(null);
            return;
        }

        if (!assistantMessage) {
            assistantMessage = assistantAppendAnswer(
                answer,
                citations,
                notice
            );
        } else {
            if (notice) {
                assistantRenderNotice(assistantMessage, notice);
            }
            assistantRenderCitations(assistantMessage, citations);
        }

        assistantHistory.push({ role: "assistant", content: answer });
        if (assistantHistory.length > 20) {
            assistantHistory = assistantHistory.slice(-20);
        }

        if (!speechQueued) {
            enqueueAssistantSpeech(answer);
        }

        assistantSpeechStreamDone = true;
        processAssistantSpeechQueue();

        if (
            !speechQueued
            && !assistantLive
            && !assistantIsSpeaking()
            && !assistantSpeechQueue.length
        ) {
            setAssistantStatus(null);
        }
    } catch (error) {
        if (error?.name === "AbortError") return;
        if (token !== assistantRequestToken) return;

        console.error("Assistant request failed:", error);

        assistantAppendError(
            "Unable to connect to the assistant service. Please try again."
        );
        setAssistantStatus(null);
    } finally {
        if (token === assistantRequestToken) {
            assistantBusy = false;
            if (assistantSend) assistantSend.disabled = false;
            assistantSpeechStreamDone = true;
            processAssistantSpeechQueue();
            syncAssistantStopButton();
        }

        if (assistantAbortController === controller) {
            assistantAbortController = null;
        }
    }
}


/* --------------------------------------------------------------------------
   Spoken questions (live, VAD-driven)
   -------------------------------------------------------------------------- */

function assistantMicSupportMessage() {
    if (!window.isSecureContext) {
        return (
            "Microphone access needs HTTPS or localhost. "
            + "Open http://localhost:5000 on this machine (not the LAN IP), "
            + "serve the app over HTTPS, or enable "
            + "chrome://flags/#unsafely-treat-insecure-origin-as-secure "
            + "for this address."
        );
    }

    const hasGetUserMedia = Boolean(
        navigator.mediaDevices?.getUserMedia
        || navigator.getUserMedia
        || navigator.webkitGetUserMedia
        || navigator.mozGetUserMedia
    );

    if (!hasGetUserMedia) {
        return (
            "This browser does not support microphone capture. "
            + "Try Chrome, Edge, or Firefox."
        );
    }

    if (typeof MediaRecorder === "undefined") {
        return (
            "This browser does not support audio recording. "
            + "Try Chrome, Edge, or Firefox."
        );
    }

    if (
        typeof window.AudioContext === "undefined"
        && typeof window.webkitAudioContext === "undefined"
    ) {
        return (
            "This browser does not support live audio analysis. "
            + "Try Chrome, Edge, or Firefox."
        );
    }

    return null;
}


function getAssistantUserMedia(constraints) {
    if (navigator.mediaDevices?.getUserMedia) {
        return navigator.mediaDevices.getUserMedia(constraints);
    }

    const legacy = navigator.getUserMedia
        || navigator.webkitGetUserMedia
        || navigator.mozGetUserMedia;

    if (!legacy) {
        return Promise.reject(
            new DOMException(
                "Microphone capture is unavailable.",
                "NotSupportedError"
            )
        );
    }

    return new Promise((resolve, reject) => {
        legacy.call(navigator, constraints, resolve, reject);
    });
}


async function toggleAssistantLive() {
    if (assistantLive) {
        stopAssistantLive();
        return;
    }

    await startAssistantLive();
}


async function startAssistantLive() {
    if (!analysisId) {
        openAssistant();
        assistantAppendError("Analyze a recording first.");
        return;
    }

    const supportMessage = assistantMicSupportMessage();

    if (supportMessage) {
        openAssistant();
        assistantAppendError(supportMessage);
        return;
    }

    ensureAssistantAudioContext();

    openAssistant();
    stopAssistantSpeech();

    if (audioElement && !audioElement.paused) {
        audioElement.pause();
    }

    setAssistantStatus("Starting microphone…");

    try {
        const stream = await getAssistantUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
            },
        });

        if (!assistantOpen) {
            stream.getTracks().forEach((track) => track.stop());
            return;
        }

        const AudioContextClass =
            window.AudioContext || window.webkitAudioContext;

        assistantLiveStream = stream;
        assistantLiveContext = new AudioContextClass();

        if (assistantLiveContext.state === "suspended") {
            await assistantLiveContext.resume();
        }

        assistantLiveSource = assistantLiveContext.createMediaStreamSource(
            stream
        );
        assistantLiveAnalyser = assistantLiveContext.createAnalyser();
        assistantLiveAnalyser.fftSize = 1024;
        assistantLiveSource.connect(assistantLiveAnalyser);

        assistantLive = true;
        assistantLiveSpeechMs = 0;
        assistantLiveSilenceMs = 0;
        assistantLiveHasSpeech = false;
        assistantLiveProcessing = false;
        assistantLiveTtsStartedAt = 0;

        assistantMic?.classList.add("is-recording");
        diveAiMic?.classList.add("is-recording");
        assistantMic?.setAttribute("aria-label", "Stop listening");
        diveAiMic?.setAttribute("aria-label", "Stop listening");

        setAssistantStatus("Listening…");

        assistantLiveTimer = setInterval(
            assistantVadTick,
            ASSISTANT_VAD.frameMs
        );
    } catch (error) {
        console.error("Assistant microphone failed:", error);
        stopAssistantLive();

        const name = error?.name || "";

        if (name === "NotAllowedError" || name === "SecurityError") {
            assistantAppendError(
                "Microphone access was denied. Allow the microphone for "
                + "this site in your browser settings."
            );
        } else if (
            name === "NotFoundError"
            || name === "DevicesNotFoundError"
        ) {
            assistantAppendError(
                "No microphone was found. Connect a microphone and try again."
            );
        } else if (
            name === "NotReadableError"
            || name === "TrackStartError"
        ) {
            assistantAppendError(
                "The microphone is already in use by another app."
            );
        } else {
            assistantAppendError("Unable to access the microphone.");
        }

        setAssistantStatus(null);
    }
}


function stopAssistantLive() {
    assistantLive = false;

    if (assistantLiveTimer) {
        clearInterval(assistantLiveTimer);
        assistantLiveTimer = null;
    }

    if (assistantLiveRecorder?.state === "recording") {
        try {
            assistantLiveRecorder.assistantCancel = true;
            assistantLiveRecorder.stop();
        } catch {
            /* ignore */
        }
    }

    assistantLiveRecorder = null;
    assistantLiveChunks = [];

    if (assistantLiveStream) {
        assistantLiveStream.getTracks().forEach((track) => track.stop());
        assistantLiveStream = null;
    }

    if (assistantLiveContext) {
        try {
            assistantLiveContext.close();
        } catch {
            /* ignore */
        }
        assistantLiveContext = null;
    }

    assistantLiveSource = null;
    assistantLiveAnalyser = null;
    assistantLiveHasSpeech = false;
    assistantLiveSpeechMs = 0;
    assistantLiveSilenceMs = 0;
    assistantLiveTtsStartedAt = 0;

    assistantMic?.classList.remove("is-recording");
    diveAiMic?.classList.remove("is-recording");
    assistantMic?.setAttribute("aria-label", "Start listening");
    diveAiMic?.setAttribute("aria-label", "Ask by voice");
}


function interruptAssistantAnswer() {
    assistantRequestToken += 1;
    assistantBusy = false;

    if (assistantAbortController) {
        assistantAbortController.abort();
        assistantAbortController = null;
    }

    if (assistantSend) assistantSend.disabled = false;

    stopAssistantSpeech();
    syncAssistantStopButton();
}


function assistantVadTick() {
    if (!assistantLive || !assistantLiveAnalyser) return;
    if (assistantLiveProcessing) return;
    if (audioElement && !audioElement.paused) return;

    if (assistantLiveContext?.state === "suspended") {
        assistantLiveContext.resume().catch(() => {});
    }

    const data = new Uint8Array(assistantLiveAnalyser.fftSize);
    assistantLiveAnalyser.getByteTimeDomainData(data);

    let sum = 0;

    for (let index = 0; index < data.length; index += 1) {
        const value = (data[index] - 128) / 128;
        sum += value * value;
    }

    const rms = Math.sqrt(sum / data.length);
    const speaking = assistantIsSpeaking();
    const threshold = speaking
        ? ASSISTANT_VAD.speakingThreshold
        : ASSISTANT_VAD.speechThreshold;

    if (
        speaking
        && assistantLiveTtsStartedAt
        && Date.now() - assistantLiveTtsStartedAt
            < ASSISTANT_VAD.bargeInGraceMs
    ) {
        return;
    }

    if (rms > threshold) {
        assistantLiveSpeechMs += ASSISTANT_VAD.frameMs;
        assistantLiveSilenceMs = 0;

        const requiredMs = speaking
            ? ASSISTANT_VAD.bargeInMinMs
            : ASSISTANT_VAD.minSpeechMs;

        if (
            !speaking
            && !assistantLiveRecorder
            && assistantLiveSpeechMs >= ASSISTANT_VAD.earlySpeechMs
        ) {
            startAssistantUtterance();
        }

        if (
            assistantLiveSpeechMs >= requiredMs
            && !assistantLiveHasSpeech
        ) {
            assistantLiveHasSpeech = true;

            if (
                assistantBusy
                || assistantSpeechActive
                || assistantIsSpeaking()
            ) {
                interruptAssistantAnswer();
                setAssistantStatus("Listening…");
            }

            startAssistantUtterance();
        }
    } else {
        assistantLiveSilenceMs += ASSISTANT_VAD.frameMs;
        assistantLiveSpeechMs = 0;

        if (assistantLiveSilenceMs >= ASSISTANT_VAD.silenceMs) {
            assistantLiveSilenceMs = 0;

            if (assistantLiveHasSpeech) {
                assistantLiveHasSpeech = false;
                stopAssistantUtterance();
            } else if (assistantLiveRecorder) {
                cancelAssistantUtterance();
            }
        }
    }
}


function cancelAssistantUtterance() {
    if (!assistantLiveRecorder) return;

    assistantLiveRecorder.assistantCancel = true;

    if (assistantLiveRecorder.state === "recording") {
        try {
            assistantLiveRecorder.stop();
        } catch {
            /* ignore */
        }
    }
}


function startAssistantUtterance() {
    if (assistantLiveRecorder?.state === "recording") return;
    if (!assistantLiveStream) return;

    const mimeType = getSupportedRecordingMimeType();
    const options = mimeType ? { mimeType } : undefined;

    let recorder = null;

    try {
        recorder = options
            ? new MediaRecorder(assistantLiveStream, options)
            : new MediaRecorder(assistantLiveStream);
    } catch (error) {
        console.error("Unable to start assistant recorder:", error);
        return;
    }

    const chunks = [];

    recorder.assistantCancel = false;

    recorder.addEventListener("dataavailable", (event) => {
        if (event.data?.size > 0) chunks.push(event.data);
    });

    recorder.addEventListener(
        "stop",
        () => finishAssistantUtterance(recorder, chunks),
        { once: true }
    );

    assistantLiveRecorder = recorder;
    assistantLiveChunks = chunks;

    try {
        recorder.start(100);
    } catch (error) {
        console.error("Unable to start assistant recorder:", error);

        if (assistantLiveRecorder === recorder) {
            assistantLiveRecorder = null;
            assistantLiveChunks = [];
        }
    }
}


function stopAssistantUtterance() {
    if (assistantLiveRecorder?.state === "recording") {
        try {
            assistantLiveRecorder.stop();
        } catch {
            /* ignore */
        }
    }
}


async function finishAssistantUtterance(recorder, chunks) {
    const cancel = Boolean(recorder?.assistantCancel);
    const mimeType = recorder?.mimeType || "audio/webm";
    const blob = new Blob(chunks || [], { type: mimeType });

    if (assistantLiveRecorder === recorder) {
        assistantLiveRecorder = null;
        assistantLiveChunks = [];
    }

    if (cancel || !blob.size) {
        if (
            assistantLive
            && !assistantSpeechActive
            && !assistantIsSpeaking()
        ) {
            setAssistantStatus("Listening…");
        }
        return;
    }

    if (assistantLiveProcessing) return;

    assistantLiveProcessing = true;
    setAssistantStatus("Transcribing…");

    try {
        const extension = getAudioExtension(mimeType);
        const formData = new FormData();

        formData.append("audio", blob, `question.${extension}`);

        const response = await fetch("/api/assistant/transcribe", {
            method: "POST",
            body: formData,
        });

        let data = null;

        try {
            data = await response.json();
        } catch {
            data = null;
        }

        if (!response.ok || !data || data.success !== true) {
            assistantAppendError(
                (data && data.error)
                || "The question could not be transcribed."
            );
            setAssistantStatus(assistantLive ? "Listening…" : null);
            return;
        }

        const text = String(data.text || "").trim();

        if (!text) {
            setAssistantStatus(assistantLive ? "Listening…" : null);
            return;
        }

        askAssistant(text);
    } catch (error) {
        console.error("Assistant transcription failed:", error);

        assistantAppendError(
            "Unable to transcribe the question. Please try again."
        );
        setAssistantStatus(assistantLive ? "Listening…" : null);
    } finally {
        assistantLiveProcessing = false;
    }
}


/* --------------------------------------------------------------------------
   Spoken answers (sentence queue with TTS prefetch)
   -------------------------------------------------------------------------- */

let assistantTtsDisabled = false;


function assistantIsSpeaking() {
    if (assistantBrowserSpeaking) return true;
    if (assistantAudio && !assistantAudio.paused) return true;
    if (assistantAudioSources.size) return true;

    if (
        assistantAudioContext
        && assistantNextStartTime > assistantAudioContext.currentTime + 0.02
    ) {
        return true;
    }

    return false;
}


function syncAssistantStopButton() {
    if (!assistantStop) return;

    assistantStop.hidden = !(
        assistantBusy
        || assistantSpeechActive
        || assistantSpeechQueue.length
        || assistantIsSpeaking()
    );
}


function assistantAudioSupported() {
    return Boolean(window.AudioContext || window.webkitAudioContext);
}


function ensureAssistantAudioContext() {
    if (!assistantAudioSupported()) return null;

    if (!assistantAudioContext) {
        const AudioContextCtor =
            window.AudioContext || window.webkitAudioContext;
        assistantAudioContext = new AudioContextCtor();
        assistantAudioGain = assistantAudioContext.createGain();
        assistantAudioGain.gain.value = 1;
        assistantAudioGain.connect(assistantAudioContext.destination);
    }

    if (assistantAudioContext.state === "suspended") {
        assistantAudioContext.resume().catch(() => {});
    }

    return assistantAudioContext;
}


function stopAssistantWebAudio() {
    const context = assistantAudioContext;
    const sources = Array.from(assistantAudioSources);
    assistantAudioSources.clear();
    assistantNextStartTime = 0;

    if (context && assistantAudioGain) {
        try {
            const now = context.currentTime;
            assistantAudioGain.gain.cancelScheduledValues(now);
            assistantAudioGain.gain.setValueAtTime(
                assistantAudioGain.gain.value || 1,
                now
            );
            assistantAudioGain.gain.linearRampToValueAtTime(0, now + 0.03);
            window.setTimeout(() => {
                try {
                    assistantAudioGain.gain.cancelScheduledValues(
                        context.currentTime
                    );
                    assistantAudioGain.gain.setValueAtTime(
                        1,
                        context.currentTime
                    );
                } catch {
                    /* ignore */
                }
            }, 45);
        } catch {
            /* ignore */
        }
    }

    sources.forEach((source) => {
        try {
            source.stop(context ? context.currentTime + 0.03 : 0);
        } catch {
            try {
                source.stop();
            } catch {
                /* ignore */
            }
        }
    });
}


function cleanupAssistantAudioElement() {
    const audio = assistantAudio;
    assistantAudio = null;

    if (audio) {
        try {
            audio.pause();
        } catch {
            /* ignore */
        }

        try {
            audio.dispatchEvent(new Event("ended"));
        } catch {
            /* ignore */
        }
    }

    if (assistantAudioURL) {
        URL.revokeObjectURL(assistantAudioURL);
        assistantAudioURL = null;
    }
}


function stopAssistantSpeech() {
    assistantSpeechGeneration += 1;
    assistantSpeechQueue = [];
    assistantSpeechActive = false;
    assistantSpeechStreamDone = true;
    assistantBrowserSpeaking = false;
    assistantTtsInFlight = 0;
    assistantLiveTtsStartedAt = 0;

    stopAssistantWebAudio();
    cleanupAssistantAudioElement();

    if (window.speechSynthesis) {
        try {
            speechSynthesis.cancel();
        } catch {
            /* ignore */
        }
    }

    syncAssistantStopButton();
}


async function fetchAssistantTts(text) {
    const response = await fetch("/api/assistant/tts", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
    });

    if (!response.ok) {
        throw new Error("tts unavailable");
    }

    return response.blob();
}


function assistantSpeechText(text) {
    return String(text || "")
        .replace(
            /\[\s*\d{1,3}:\d{2}(?:\s*[-–—,]\s*\d{1,3}:\d{2})*\s*\]/g,
            ""
        )
        .replace(/[*_`#>~|\[\]]/g, "")
        .replace(/\s+([.,!?;:])/g, "$1")
        .replace(/\s+/g, " ")
        .trim();
}


function startAssistantTtsFetch(item) {
    if (!item || item.promise || assistantTtsDisabled) return;
    if (item.generation !== assistantSpeechGeneration) return;

    assistantTtsInFlight += 1;
    item.promise = fetchAssistantTts(item.text)
        .catch(() => null)
        .finally(() => {
            assistantTtsInFlight = Math.max(0, assistantTtsInFlight - 1);
            pumpAssistantTtsPrefetch();
        });
}


function pumpAssistantTtsPrefetch() {
    if (assistantTtsDisabled) return;

    for (const item of assistantSpeechQueue) {
        if (assistantTtsInFlight >= assistantTtsPrefetchLimit) break;
        if (item.generation !== assistantSpeechGeneration) continue;
        if (!item.promise) {
            startAssistantTtsFetch(item);
        }
    }
}


function enqueueAssistantSpeech(text) {
    const clean = assistantSpeechText(text);

    if (!clean) return;

    const item = {
        text: clean,
        generation: assistantSpeechGeneration,
        promise: null,
    };

    assistantSpeechQueue.push(item);
    pumpAssistantTtsPrefetch();
    processAssistantSpeechQueue();
}


function assistantAudioDrained() {
    if (assistantAudioSources.size) return false;
    if (!assistantAudioContext) return true;

    return assistantNextStartTime <= assistantAudioContext.currentTime + 0.02;
}


async function scheduleAssistantAudio(blob, generation) {
    const context = ensureAssistantAudioContext();

    if (!context || generation !== assistantSpeechGeneration) {
        if (generation === assistantSpeechGeneration) {
            await playAssistantAudioElement(blob, generation);
        }
        return;
    }

    let buffer = null;

    try {
        const data = await blob.arrayBuffer();
        buffer = await context.decodeAudioData(data);
    } catch {
        buffer = null;
    }

    if (generation !== assistantSpeechGeneration) return;

    if (!buffer) {
        await playAssistantAudioElement(blob, generation);
        return;
    }

    if (assistantAudioGain) {
        try {
            const now = context.currentTime;
            assistantAudioGain.gain.cancelScheduledValues(now);
            assistantAudioGain.gain.setValueAtTime(1, now);
        } catch {
            /* ignore */
        }
    }

    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(assistantAudioGain);

    const now = context.currentTime;
    const startAt = Math.max(now + 0.03, assistantNextStartTime || 0);

    if (
        assistantNextStartTime
        && startAt > assistantNextStartTime + 0.05
    ) {
        console.warn(
            "Assistant audio underrun:",
            (startAt - assistantNextStartTime).toFixed(2),
            "s"
        );
    }

    source.start(startAt);
    assistantNextStartTime = startAt + buffer.duration;
    assistantAudioSources.add(source);
    assistantLiveTtsStartedAt = Date.now();
    syncAssistantStopButton();

    source.onended = () => {
        assistantAudioSources.delete(source);
        syncAssistantStopButton();
        maybeFinishAssistantSpeech();
    };
}


function playAssistantAudioElement(blob, generation) {
    return new Promise((resolve) => {
        if (generation !== assistantSpeechGeneration) {
            resolve();
            return;
        }

        cleanupAssistantAudioElement();
        assistantAudioURL = URL.createObjectURL(blob);
        assistantAudio = new Audio(assistantAudioURL);
        assistantLiveTtsStartedAt = Date.now();
        syncAssistantStopButton();

        const finish = () => {
            cleanupAssistantAudioElement();
            resolve();
        };

        assistantAudio.addEventListener("ended", finish, { once: true });
        assistantAudio.addEventListener("error", finish, { once: true });
        assistantAudio.play().catch(finish);
    });
}


function maybeFinishAssistantSpeech() {
    if (assistantSpeechActive) return;
    if (assistantSpeechQueue.length) return;
    if (!assistantSpeechStreamDone) return;
    if (assistantIsSpeaking()) return;

    assistantLiveTtsStartedAt = 0;
    syncAssistantStopButton();
    setAssistantStatus(assistantLive ? "Listening…" : null);
}


async function processAssistantSpeechQueue() {
    if (assistantSpeechActive) return;

    if (!assistantSpeechQueue.length) {
        maybeFinishAssistantSpeech();
        return;
    }

    assistantSpeechActive = true;
    syncAssistantStopButton();

    const generation = assistantSpeechGeneration;

    try {
        while (generation === assistantSpeechGeneration) {
            if (assistantSpeechQueue.length) {
                const item = assistantSpeechQueue.shift();

                if (item.generation !== generation) continue;

                if (!item.promise && !assistantTtsDisabled) {
                    startAssistantTtsFetch(item);
                }

                pumpAssistantTtsPrefetch();
                setAssistantStatus("Speaking…");

                let blob = null;

                if (item.generation === generation && item.promise) {
                    blob = await item.promise;
                }

                if (generation !== assistantSpeechGeneration) break;

                if (blob) {
                    await scheduleAssistantAudio(blob, generation);
                } else {
                    assistantTtsDisabled = true;
                    await speakBrowserSentence(item.text, generation);
                }

                continue;
            }

            if (
                assistantSpeechStreamDone
                && assistantAudioDrained()
                && !assistantIsSpeaking()
            ) {
                break;
            }

            await new Promise((resolve) => setTimeout(resolve, 40));
        }
    } finally {
        if (generation === assistantSpeechGeneration) {
            assistantSpeechActive = false;
            syncAssistantStopButton();

            if (assistantSpeechQueue.length || !assistantSpeechStreamDone) {
                processAssistantSpeechQueue();
            } else {
                maybeFinishAssistantSpeech();
            }
        }
    }
}


function speakBrowserSentence(text, generation) {
    return new Promise((resolve) => {
        if (
            !window.speechSynthesis
            || typeof SpeechSynthesisUtterance === "undefined"
        ) {
            resolve();
            return;
        }

        try {
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.02;

            const finish = () => {
                assistantBrowserSpeaking = false;
                syncAssistantStopButton();
                resolve();
            };

            utterance.onend = finish;
            utterance.onerror = finish;

            assistantBrowserSpeaking = true;
            assistantLiveTtsStartedAt = Date.now();
            syncAssistantStopButton();

            speechSynthesis.speak(utterance);
        } catch {
            resolve();
        }
    });
}


/* --------------------------------------------------------------------------
   Wiring
   -------------------------------------------------------------------------- */

diveAiToggle?.addEventListener("click", toggleAssistant);
diveAiMic?.addEventListener("click", toggleAssistantLive);
assistantMic?.addEventListener("click", toggleAssistantLive);
assistantClose?.addEventListener("click", closeAssistant);
assistantStop?.addEventListener("click", () => {
    interruptAssistantAnswer();
    setAssistantStatus(assistantLive ? "Listening…" : null);
});

assistantForm?.addEventListener("submit", (event) => {
    event.preventDefault();

    const question = assistantInput?.value || "";

    if (!question.trim()) return;

    ensureAssistantAudioContext();
    askAssistant(question);
});

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && assistantOpen) {
        closeAssistant();
    }
});

resetButton?.addEventListener("click", resetAssistant);

syncDivePlayback();
syncAssistantAvailability();
