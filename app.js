const form = document.getElementById("tts-form");
const textInput = document.getElementById("text");
const speakerSelect = document.getElementById("speaker");
const audioPlayer = document.getElementById("audio-player");
const statusEl = document.getElementById("status");
const submitButton = document.getElementById("submit-button");
const streamingModeCheckbox = document.getElementById("streaming-mode");

async function fetchSpeakers() {
  try {
    const response = await fetch("/api/speakers");
    if (!response.ok) {
      throw new Error(`Request failed with status ${response.status}`);
    }
    const speakers = await response.json();
    speakerSelect.innerHTML = "";
    speakers.forEach(({ id, label }) => {
      const option = document.createElement("option");
      option.value = id;
      option.textContent = label;
      speakerSelect.append(option);
    });
  } catch (error) {
    console.error("Unable to fetch speakers", error);
    setStatus("Unable to load voices. Try refreshing the page.", "error");
  }
}

function setStatus(message, type = "") {
  statusEl.textContent = message;
  statusEl.className = `status ${type}`.trim();
}

async function generateSpeech(event) {
  event.preventDefault();
  const text = textInput.value.trim();
  const speaker = speakerSelect.value;
  const useStreaming = streamingModeCheckbox.checked;

  if (!text) {
    setStatus("Please enter some text before generating audio.", "error");
    return;
  }

  setStatus(useStreaming 
    ? "Generating and streaming speech…" 
    : "Generating speech… this can take a bit on first run.");
  submitButton.disabled = true;

  try {
    if (useStreaming) {
      await generateSpeechStreaming(text, speaker);
    } else {
      await generateSpeechNonStreaming(text, speaker);
    }
  } catch (error) {
    console.error("TTS generation failed", error);
    setStatus(error.message, "error");
  } finally {
    submitButton.disabled = false;
  }
}

async function generateSpeechNonStreaming(text, speaker) {
  const response = await fetch("/api/tts", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text, speaker }),
  });

  if (!response.ok) {
    const errorPayload = await response.json().catch(() => ({}));
    const message =
      errorPayload.error || `TTS request failed with status ${response.status}`;
    throw new Error(message);
  }

  const blob = await response.blob();
  const blobUrl = URL.createObjectURL(blob);
  audioPlayer.src = blobUrl;
  await audioPlayer.play().catch(() => {
    /* Ignore autoplay blocking */
  });
  setStatus("Speech generated. Enjoy!", "success");
}

async function generateSpeechStreaming(text, speaker) {
  // Initialize Web Audio API for streaming playback
  const audioContext = new (window.AudioContext || window.webkitAudioContext)();
  let chunkIndex = 0;
  let sampleRate = 24000; // Default, will be updated from metadata
  
  // ONE-CHUNK LOOKAHEAD BUFFER: Wait for next chunk before playing current one
  // This ensures smooth playback: chunk N is played only when chunk N+1 arrives
  const chunkBuffer = []; // Buffer to hold chunks: [current, next]
  let nextScheduledTime = null;
  let isPlaying = false;
  let scheduledChunkCount = 0; // Track how many chunks we've scheduled
  let totalSamples = 0;

  const response = await fetch("/api/tts/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text, speaker }),
  });

  if (!response.ok) {
    const errorPayload = await response.json().catch(() => ({}));
    const message =
      errorPayload.error || `TTS request failed with status ${response.status}`;
    throw new Error(message);
  }

  // Get transliterated text from header if available
  const transliteratedText = response.headers.get("X-Transliterated-Text");
  if (transliteratedText) {
    try {
      const decoded = atob(transliteratedText);
      if (decoded !== text) {
        console.log("Transliterated text:", decoded);
      }
    } catch (e) {
      // Ignore decoding errors
    }
  }

  setStatus("Receiving audio chunks…");
  
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let textBuffer = "";

  // Function to add audio chunk with one-chunk lookahead buffering
  function addAudioChunk(audioData, numSamples) {
    try {
      // Create AudioBuffer
      const audioBuffer = audioContext.createBuffer(1, numSamples, sampleRate);
      audioBuffer.getChannelData(0).set(audioData);
      
      const chunkDuration = numSamples / sampleRate;
      chunkIndex++;
      totalSamples += numSamples;
      
      // ONE-CHUNK LOOKAHEAD: Add chunk to buffer
      chunkBuffer.push({ 
        buffer: audioBuffer, 
        duration: chunkDuration, 
        samples: numSamples,
        index: chunkIndex 
      });
      
      // ONE-CHUNK LOOKAHEAD: If we have at least 2 chunks, play the first one
      // This ensures: chunk N is played only when chunk N+1 arrives
      if (chunkBuffer.length >= 2) {
        // Play the first chunk in buffer (chunk N)
        const chunkToPlay = chunkBuffer.shift(); // Remove from buffer
        
        if (!isPlaying) {
          // Start playing for the first time
          isPlaying = true;
          // Initialize nextScheduledTime for perfect sequential timing
          const now = audioContext.currentTime;
          nextScheduledTime = now + 0.05;
          console.log(`🎵 Started playback with lookahead buffer (chunk ${chunkToPlay.index} ready, chunk ${chunkBuffer[0].index} buffered) at ${now.toFixed(3)}s`);
        }
        
        // Schedule the chunk to play with perfect timing
        // CRITICAL: scheduleChunk will handle continuous timing and update nextScheduledTime
        scheduleChunk(chunkToPlay.buffer, chunkToPlay.duration);
        scheduledChunkCount++;
      } else if (chunkBuffer.length === 1) {
        // First chunk arrived - wait for second chunk before playing
        console.log(`⏳ Chunk ${chunkIndex} buffered, waiting for next chunk before playback...`);
      }
      
      const bufferedDuration = totalSamples / sampleRate;
      setStatus(`Streaming audio… (chunk ${chunkIndex}, ${bufferedDuration.toFixed(1)}s)`);
    } catch (error) {
      console.warn("Failed to add audio chunk:", error);
    }
  }
  
  // Schedule a single chunk with perfect timing - ZERO GAPS
  function scheduleChunk(audioBuffer, duration) {
    if (!isPlaying) return;
    
    const currentTime = audioContext.currentTime;
    
    // CRITICAL FIX: Always use nextScheduledTime if set, even if slightly in the past
    // This ensures continuous playback without gaps, regardless of when chunks arrive
    let playTime;
    if (nextScheduledTime !== null) {
      // If nextScheduledTime is in the past (within 0.1s tolerance), use currentTime + tiny offset
      // Otherwise use nextScheduledTime for perfect sequential timing
      if (nextScheduledTime < currentTime - 0.1) {
        // nextScheduledTime is too far in the past, start from now
        playTime = currentTime + 0.01;
        console.warn(`⚠️ nextScheduledTime too far in past, resetting to ${playTime.toFixed(3)}s`);
      } else if (nextScheduledTime < currentTime) {
        // nextScheduledTime is slightly in the past, use it anyway (continuous playback)
        playTime = nextScheduledTime;
      } else {
        // nextScheduledTime is in the future, use it (perfect timing)
        playTime = nextScheduledTime;
      }
    } else {
      // First chunk - start slightly in the future
      playTime = currentTime + 0.05;
    }
    
    // Create and schedule source
    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioContext.destination);
    source.start(playTime);
    
    // CRITICAL: Update next scheduled time to exactly when this chunk ends
    // This ensures ZERO gaps between chunks - next chunk starts exactly when this ends
    nextScheduledTime = playTime + duration;
    
    // Debug log for timing verification
    if (scheduledChunkCount <= 5) {
      console.log(`⏱️ Chunk ${scheduledChunkCount}: start=${playTime.toFixed(3)}s (current=${currentTime.toFixed(3)}s), duration=${duration.toFixed(3)}s, next=${nextScheduledTime.toFixed(3)}s`);
    }
  }
  
  // Function to parse newline-delimited JSON
  function parseNDJSON(text) {
    const lines = text.split("\n");
    const parsed = [];
    let remaining = "";
    
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (i === lines.length - 1) {
        // Last line might be incomplete
        remaining = line;
        break;
      }
      
      if (line.trim()) {
        try {
          parsed.push(JSON.parse(line));
        } catch (e) {
          console.warn("Failed to parse JSON line:", line);
        }
      }
    }
    
    return { parsed, remaining };
  }

  try {
    while (true) {
      const { done, value } = await reader.read();
      
      if (done) {
        // Process any remaining buffer
        if (textBuffer.trim()) {
          const { parsed } = parseNDJSON(textBuffer);
          for (const item of parsed) {
            await processMessage(item);
          }
        }
        break;
      }

      // Decode bytes to text and append to buffer
      textBuffer += decoder.decode(value, { stream: true });
      
      // Parse complete JSON lines
      const { parsed, remaining } = parseNDJSON(textBuffer);
      textBuffer = remaining;

      // Process each parsed message
      for (const item of parsed) {
        await processMessage(item);
      }
    }

    // Handle any remaining chunks in buffer after stream ends
    // With one-chunk lookahead, we need to play the last chunk
    if (chunkBuffer.length > 0) {
      if (!isPlaying) {
        // If we never started playing (only 1 chunk received), play it now
        isPlaying = true;
        nextScheduledTime = audioContext.currentTime + 0.05;
        console.log(`🎵 Starting playback with final chunk (only 1 chunk received)`);
      }
      
      // Play all remaining chunks in buffer
      while (chunkBuffer.length > 0) {
        const chunkToPlay = chunkBuffer.shift();
        scheduleChunk(chunkToPlay.buffer, chunkToPlay.duration);
        scheduledChunkCount++;
      }
    }
    
    if (chunkIndex > 0) {
      setStatus(`Playing ${chunkIndex} chunks (${(totalSamples / sampleRate).toFixed(1)}s)`, "success");
    } else {
      setStatus("No audio chunks received", "error");
    }
  } catch (error) {
    console.error("Streaming error:", error);
    setStatus(`Error: ${error.message}`, "error");
    throw error;
  }

  async function processMessage(msg) {
    if (msg.type === "metadata") {
      sampleRate = msg.sample_rate || 24000;
      console.log("Received metadata:", msg);
    } else if (msg.type === "audio") {
      // Decode base64 audio data
      const binaryString = atob(msg.data);
      const audioBytes = new Uint8Array(binaryString.length);
      for (let i = 0; i < binaryString.length; i++) {
        audioBytes[i] = binaryString.charCodeAt(i);
      }
      
      // Convert bytes to Float32Array (4 bytes per float)
      const audioData = new Float32Array(audioBytes.buffer, 0, msg.samples);
      
      // Add the chunk for seamless playback
      addAudioChunk(audioData, msg.samples);
    } else if (msg.type === "error") {
      throw new Error(msg.message || "Unknown error during streaming");
    }
  }
}

form.addEventListener("submit", generateSpeech);
document.addEventListener("DOMContentLoaded", fetchSpeakers);

