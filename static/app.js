
const $ = id => document.getElementById(id);

let history = [];
let imageData = null;
let recorder = null;
let audioChunks = [];
let cameraStream = null;
let lastAnswer = "";
let currentAudio = null;

// API headers
const headers = () => {
    const h = {};
    const token = $("token").value.trim();

    if (token) {
        h.Authorization = `Bearer ${token}`;
    }

    return h;
};

// Display chat messages
function bubble(text, kind = "bot", sources = []) {
    const el = document.createElement("article");

    el.className = kind;
    el.textContent = text;

    if (sources && sources.length > 0) {
        const sourceElement = document.createElement("div");

        sourceElement.className = "sources";

        sourceElement.textContent =
            "Sources: " +
            sources.slice(0, 8).map(source => {
                if (source.type === "pdf") {
                    return `PDF page ${source.page}`;
                }

                return source.url || "Web source";
            }).join(" | ");

        el.appendChild(sourceElement);
    }

    $("messages").appendChild(el);
    $("messages").scrollTop = $("messages").scrollHeight;

    return el;
}

// Check backend status
async function check() {
    try {
        const response = await fetch("/api/health");
        const data = await response.json();

        $("status").textContent = data.configured
            ? "● Connected"
            : "⚠ Configure API keys";

    } catch (error) {
        $("status").textContent = "● Server offline";
    }
}

check();

// Image upload
function setImage(file) {
    if (!file) return;

    const allowedTypes = [
        "image/png",
        "image/jpeg",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type) || file.size > 5e6) {
        alert("Use PNG, JPEG, or WebP images under 5MB.");
        return;
    }

    const reader = new FileReader();

    reader.onload = () => {
        imageData = reader.result;

        $("thumbnail").src = imageData;
        $("preview").hidden = false;
    };

    reader.onerror = () => {
        alert("Could not read the selected image.");
    };

    reader.readAsDataURL(file);
}

$("image").addEventListener("change", event => {
    setImage(event.target.files[0]);
});

// Remove selected image
$("remove").onclick = () => {
    imageData = null;

    $("preview").hidden = true;
    $("thumbnail").src = "";
    $("image").value = "";
};

// Chat submission
$("chatForm").addEventListener("submit", async event => {
    event.preventDefault();

    const message = $("message").value.trim();

    if (!message) return;

    const prior = history.slice(-8);

    bubble(message, "user");

    $("message").value = "";
    $("send").disabled = true;

    const pending = bubble("Thinking...");

    try {
        const response = await fetch("/api/chat", {
            method: "POST",

            headers: {
                ...headers(),
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message,
                history: prior,
                image_data: imageData
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Request failed"
            );
        }

        pending.textContent = data.answer || "No answer received.";

        lastAnswer = data.answer || "";

        if (data.sources && data.sources.length > 0) {
            const sourceElement = document.createElement("div");

            sourceElement.className = "sources";

            sourceElement.textContent =
                "Sources: " +
                data.sources.slice(0, 8).map(source => {
                    if (source.type === "pdf") {
                        return `PDF page ${source.page}`;
                    }

                    return source.url || "Web source";
                }).join(" | ");

            pending.appendChild(sourceElement);
        }

        history.push(
            {
                role: "user",
                content: message
            },
            {
                role: "assistant",
                content: data.answer
            }
        );

        // Keep recent history only
        history = history.slice(-10);

        // Clear image after successful submission
        $("remove").click();

    } catch (error) {
        pending.textContent = "Error: " + error.message;

    } finally {
        $("send").disabled = false;

        $("messages").scrollTop =
            $("messages").scrollHeight;
    }
});

// Microphone recording
$("mic").onclick = async () => {

    // Stop recording if already active
    if (recorder && recorder.state === "recording") {
        recorder.stop();
        $("mic").textContent = "🎤 Voice";
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: true
        });

        audioChunks = [];

        recorder = new MediaRecorder(stream);

        recorder.ondataavailable = event => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        recorder.onstop = async () => {

            stream.getTracks().forEach(track => track.stop());

            const blob = new Blob(audioChunks, {
                type: recorder.mimeType
            });

            const formData = new FormData();

            const ext = blob.type.includes("mp4") ? "m4a"
                : blob.type.includes("ogg") ? "ogg" : "webm";

            formData.append("file", blob, `voice.${ext}`);

            $("mic").disabled = true;

            try {
                const response = await fetch("/api/transcribe", {
                    method: "POST",
                    headers: headers(),
                    body: formData
                });

                const output = await response.json();

                if (!response.ok) {
                    throw new Error(
                        output.detail || "Transcription failed"
                    );
                }

                $("message").value = output.text || "";

            } catch (error) {
                alert(error.message);

            } finally {
                $("mic").disabled = false;
            }
        };

        recorder.start();

        $("mic").textContent = "⏹ Stop recording";

    } catch (error) {
        alert("Microphone unavailable: " + error.message);
    }
};

// ---------- Read answer aloud ----------
let speaking = false;
let serverTts = true;   // switches off if Groq TTS is unavailable

function cleanForSpeech(text) {
    return text
        .replace(/\[PDF p\.[^\]]*\]/g, "")
        .replace(/https?:\/\/\S+/g, "")
        .replace(/[*_#`>|~]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}

// Split into sentence chunks of at most 200 characters (Groq TTS limit)
function speechChunks(text, max = 200) {
    const sentences = text.match(/[^.!?]+[.!?]*\s*/g) || [text];
    const chunks = [];
    let cur = "";

    for (const s of sentences) {
        if ((cur + s).length > max && cur) {
            chunks.push(cur.trim());
            cur = "";
        }

        let rest = s;
        while (rest.length > max) {
            const at = rest.lastIndexOf(" ", max);
            const n = at > 0 ? at : max;
            chunks.push(rest.slice(0, n).trim());
            rest = rest.slice(n);
        }
        cur += rest;
    }

    if (cur.trim()) chunks.push(cur.trim());
    return chunks;
}

function stopSpeaking() {
    speaking = false;

    if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
    }

    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }

    $("listen").textContent = "🔊 Read answer";
}

function playBlob(blob) {
    return new Promise((resolve, reject) => {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        currentAudio = audio;

        const done = fn => value => {
            URL.revokeObjectURL(url);
            if (currentAudio === audio) currentAudio = null;
            fn(value);
        };

        audio.onended = done(resolve);
        audio.onerror = done(() => reject(new Error("Audio playback failed")));
        audio.play().catch(done(reject));
    });
}

function loadVoices() {
    return new Promise(resolve => {
        const synth = window.speechSynthesis;
        const have = synth.getVoices();

        if (have.length) return resolve(have);

        const t = setTimeout(() => resolve(synth.getVoices()), 1500);
        synth.onvoiceschanged = () => {
            clearTimeout(t);
            resolve(synth.getVoices());
        };
    });
}

// Speak chunk by chunk (Chrome stops long utterances after ~15 seconds)
async function browserSpeak(chunks) {
    if (!("speechSynthesis" in window)) {
        throw new Error("No speech output available in this browser.");
    }

    const synth = window.speechSynthesis;
    synth.cancel();

    const voices = await loadVoices();
    const voice = voices.find(v => /^en/i.test(v.lang));

    for (const text of chunks) {
        if (!speaking) return;

        await new Promise((resolve, reject) => {
            const utter = new SpeechSynthesisUtterance(text);
            if (voice) { utter.voice = voice; utter.lang = voice.lang; }

            utter.onend = resolve;
            utter.onerror = event => {
                if (event.error === "canceled" || event.error === "interrupted") {
                    resolve();
                } else {
                    reject(new Error("Browser speech failed: " + event.error));
                }
            };

            synth.resume();
            synth.speak(utter);
        });
    }
}
async function fetchSpeech(text) {
    const response = await fetch("/api/speak", {
        method: "POST",
        headers: { ...headers(), "Content-Type": "application/json" },
        body: JSON.stringify({ text })
    });

    if (!response.ok) {
        throw new Error("server-tts-unavailable");
    }

    return response.blob();
}

$("listen").onclick = async () => {

    // Second click stops playback
    if (speaking) {
        stopSpeaking();
        return;
    }

    if (!lastAnswer) {
        alert("Ask a question first.");
        return;
    }

    const chunks = speechChunks(cleanForSpeech(lastAnswer));

    if (!chunks.length) return;

    speaking = true;
    $("listen").textContent = "⏹ Stop reading";

    try {
        let i = 0;

        if (serverTts) {
            // Fetch the next chunk while the current one plays
            let next = fetchSpeech(chunks[0]);

            for (; i < chunks.length && speaking; i++) {
                let blob;

                try {
                    blob = await next;
                } catch (error) {
                    serverTts = false;   // use the browser voice from here on
                    break;
                }

                next = i + 1 < chunks.length
                    ? fetchSpeech(chunks[i + 1])
                    : null;

                if (next) next.catch(() => {});   // avoid unhandled rejection

                await playBlob(blob);

                if (!next) { i++; break; }
            }
        }

        if (speaking && i < chunks.length) {
            await browserSpeak(chunks.slice(i));
        }

    } catch (error) {
        if (speaking) alert(error.message);

    } finally {
        stopSpeaking();
    }
};

// Start camera
$("camera").onclick = async () => {

    if (!navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia) {

        alert(
            "Camera access is not supported. " +
            "Use HTTPS or localhost and try again."
        );

        return;
    }

    try {
        // Close any previously running camera
        stopCamera();

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: {
                    ideal: "environment"
                },
                width: {
                    ideal: 1280
                },
                height: {
                    ideal: 720
                }
            },
            audio: false
        });

        const video = $("video");

        video.srcObject = cameraStream;
        video.muted = true;
        video.autoplay = true;
        video.playsInline = true;

        video.hidden = false;
        $("cameraActions").hidden = false;

        // Wait for the camera preview to start
        await video.play();

    } catch (error) {

        stopCamera();

        alert(
            "Camera could not start: " + error.message
        );
    }
};

// Stop camera and release camera hardware
function stopCamera() {

    const video = $("video");

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;
    }

    video.pause();
    video.srcObject = null;
    video.hidden = true;

    $("cameraActions").hidden = true;
}

// Close camera button
$("closeCamera").onclick = () => {
    stopCamera();
};

// Capture camera image
$("snap").onclick = () => {

    const video = $("video");
    const canvas = $("canvas");

    if (!cameraStream ||
        !video.videoWidth ||
        !video.videoHeight) {

        alert("Camera is not ready. Please wait a moment.");
        return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    if (!context) {
        alert("Could not capture the image.");
        return;
    }

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    canvas.toBlob(blob => {

        if (!blob) {
            alert("Image capture failed.");
            return;
        }

        const file = new File(
            [blob],
            "camera-capture.jpg",
            {
                type: "image/jpeg"
            }
        );

        setImage(file);

        stopCamera();

    }, "image/jpeg", 0.85);
};

// Stop camera if the page is being closed
window.addEventListener("beforeunload", () => {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
    }
});
