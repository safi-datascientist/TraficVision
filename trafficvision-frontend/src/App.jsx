
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  CircleAlert,
  ClipboardCopy,
  CloudUpload,
  Download,
  FileImage,
  Gauge,
  History,
  Image as ImageIcon,
  LoaderCircle,
  Menu,
  RefreshCw,
  Scan,
  Settings,
  ShieldCheck,
  Sparkles,
  TrafficCone,
  Upload,
  Wifi,
  WifiOff,
  X,
  Zap,
} from "lucide-react";

import "./App.css";

const API_URL = (
  import.meta.env.VITE_API_URL || "https://trafic-signals.fastapicloud.dev"
).replace(/\/+$/, "");

const PREDICT_URL = `${API_URL}/predict`;
const DESCRIPTION_URL = `${API_URL}/description`;
const HEALTH_URL = `${API_URL}/`;

const HISTORY_KEY = "trafficvision_history_v1";
const MAX_HISTORY = 12;

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistory(items) {
  try {
    localStorage.setItem(
      HISTORY_KEY,
      JSON.stringify(items.slice(0, MAX_HISTORY))
    );
  } catch {
    // Ignore quota errors
  }
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);

  const [prediction, setPrediction] = useState(null);
  const [description, setDescription] = useState("");

  const [predicting, setPredicting] = useState(false);
  const [explaining, setExplaining] = useState(false);

  const [apiStatus, setApiStatus] = useState("checking");
  const [apiClasses, setApiClasses] = useState(43);

  // Backend connection states
  const [checkingAPI, setCheckingAPI] = useState(false);
  const [lastChecked, setLastChecked] = useState(null);
  const [apiLatency, setApiLatency] = useState(null);

  const [error, setError] = useState("");
  const [descriptionError, setDescriptionError] = useState("");

  const [activeNav, setActiveNav] = useState("recognition");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [history, setHistory] = useState(() => loadHistory());
  const [toasts, setToasts] = useState([]);
  const [autoExplain, setAutoExplain] = useState(false);

  const inputRef = useRef(null);
  const aiPanelRef = useRef(null);
  const uploadPanelRef = useRef(null);
  const toastIdRef = useRef(0);

  // Prevent duplicate health requests
  const healthCheckInFlight = useRef(false);

  // =========================================
  // TOASTS
  // =========================================

  const pushToast = useCallback((message, type = "info") => {
    const id = ++toastIdRef.current;

    setToasts((prev) => [...prev, { id, message, type }]);

    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3800);
  }, []);

  // =========================================
  // API HEALTH CHECK
  // Manual refresh + one initial check only
  // =========================================

  const checkAPI = useCallback(async (manual = false) => {
    if (healthCheckInFlight.current) return;

    healthCheckInFlight.current = true;
    setCheckingAPI(true);

    const startTime = performance.now();
    const controller = new AbortController();

    const timeout = setTimeout(() => {
      controller.abort();
    }, 8000);

    try {
      const response = await fetch(HEALTH_URL, {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
        headers: {
          Accept: "application/json",
        },
      });

      if (!response.ok) {
        throw new Error(`Backend returned HTTP ${response.status}`);
      }

      const data = await response.json();

      const latency = Math.round(
        performance.now() - startTime
      );

      setApiStatus("connected");
      setApiLatency(latency);
      setLastChecked(new Date());

      if (data.total_classes) {
        setApiClasses(data.total_classes);
      }

      if (manual) {
        pushToast(
          `Backend connected successfully (${latency} ms)`,
          "success"
        );
      }
    } catch (err) {
      setApiStatus("disconnected");
      setApiLatency(null);
      setLastChecked(new Date());

      if (manual) {
        pushToast(
          err.name === "AbortError"
            ? "Backend connection timed out"
            : "Unable to connect to backend",
          "error"
        );
      }
    } finally {
      clearTimeout(timeout);
      healthCheckInFlight.current = false;
      setCheckingAPI(false);
    }
  }, [pushToast]);

  // Only check once when the application initially loads.
  // No background polling.
  useEffect(() => {
    checkAPI();
  }, [checkAPI]);

  // =========================================
  // NAVIGATION
  // =========================================

  function navigateTo(view) {
    setActiveNav(view);
    setSidebarOpen(false);

    if (view === "recognition") {
      uploadPanelRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    } else if (view === "ai") {
      aiPanelRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }
  }

  // =========================================
  // IMAGE HANDLING
  // =========================================

  function handleFile(selectedFile) {
    if (!selectedFile) return;

    setError("");
    setDescriptionError("");

    const allowedTypes = [
      "image/jpeg",
      "image/png",
      "image/webp",
    ];

    if (!allowedTypes.includes(selectedFile.type)) {
      setError("Please upload a JPG, PNG, or WEBP image.");
      pushToast("Unsupported file type", "error");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      pushToast("Image too large (max 10 MB)", "error");
      return;
    }

    const imageURL = URL.createObjectURL(selectedFile);

    setFile(selectedFile);
    setPreview(imageURL);
    setPrediction(null);
    setDescription("");
    setActiveNav("recognition");
  }

  function removeImage() {
    if (preview) URL.revokeObjectURL(preview);

    setFile(null);
    setPreview("");
    setPrediction(null);
    setDescription("");
    setError("");
    setDescriptionError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  function handleInputChange(event) {
    handleFile(event.target.files?.[0]);
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    handleFile(event.dataTransfer.files?.[0]);
  }

  // =========================================
  // API ERROR HANDLING
  // =========================================

  async function getAPIError(response) {
    try {
      const data = await response.json();
      return data.detail || data.message || "Something went wrong.";
    } catch {
      return `Request failed with status ${response.status}`;
    }
  }

  // =========================================
  // TRAFFIC SIGN PREDICTION
  // =========================================

  async function identifySign() {
    if (!file) return;

    setPredicting(true);
    setPrediction(null);
    setDescription("");
    setError("");
    setDescriptionError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(PREDICT_URL, {
        method: "POST",
        body: formData,
        signal: AbortSignal.timeout(120000),
      });

      if (!response.ok) {
        throw new Error(await getAPIError(response));
      }

      const data = await response.json();

      if (!data.success) {
        throw new Error("Prediction was unsuccessful.");
      }

      setPrediction(data);
      pushToast("Sign identified successfully", "success");

      const entry = {
        id: Date.now(),
        class: data.class,
        class_id: data.class_id,
        confidence:
          data.confidence_percentage ??
          Number(data.confidence || 0) * 100,
        timestamp: new Date().toISOString(),
        fileName: file.name,
      };

      setHistory((prev) => {
        const next = [entry, ...prev].slice(0, MAX_HISTORY);
        saveHistory(next);
        return next;
      });

      if (autoExplain) {
        setTimeout(() => generateExplanation(data), 300);
      }
    } catch (err) {
      if (
        err.name === "TimeoutError" ||
        err.name === "AbortError"
      ) {
        setError("Prediction timed out. Please try again.");
        pushToast("Prediction timed out", "error");
      } else {
        setError(
          err.message || "Could not connect to the prediction API."
        );
        pushToast("Prediction failed", "error");
      }
    } finally {
      setPredicting(false);
    }
  }

  // =========================================
  // GROQ AI EXPLANATION
  // =========================================

  async function generateExplanation(pred = prediction) {
    if (!pred) return;

    setExplaining(true);
    setDescription("");
    setDescriptionError("");
    setActiveNav("ai");

    try {
      const confidence =
        pred.confidence ??
        Number(pred.confidence_percentage) / 100;

      const response = await fetch(DESCRIPTION_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          class_id: Number(pred.class_id),
          confidence: Number(confidence),
        }),
        signal: AbortSignal.timeout(120000),
      });

      if (!response.ok) {
        throw new Error(await getAPIError(response));
      }

      const data = await response.json();

      if (!data.success) {
        throw new Error(
          "Could not generate the AI explanation."
        );
      }

      setDescription(data.description);
      pushToast("AI explanation ready", "success");

      setTimeout(() => {
        aiPanelRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 80);
    } catch (err) {
      if (
        err.name === "TimeoutError" ||
        err.name === "AbortError"
      ) {
        setDescriptionError(
          "AI explanation timed out. Please try again."
        );
        pushToast("Explanation timed out", "error");
      } else {
        setDescriptionError(
          err.message || "Unable to generate AI explanation."
        );
        pushToast("Explanation failed", "error");
      }
    } finally {
      setExplaining(false);
    }
  }

  // =========================================
  // UTILITIES
  // =========================================

  function copyDescription() {
    if (!description) return;

    navigator.clipboard
      ?.writeText(description)
      .then(() => pushToast("Explanation copied", "success"))
      .catch(() => pushToast("Could not copy", "error"));
  }

  function downloadResult() {
    if (!prediction) return;

    const payload = {
      class: prediction.class,
      class_id: prediction.class_id,
      confidence_percentage: confidence,
      description: description || null,
      fileName: file?.name || null,
      exportedAt: new Date().toISOString(),
      model: "ResNet50",
    };

    const blob = new Blob(
      [JSON.stringify(payload, null, 2)],
      { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");

    a.href = url;
    a.download = `trafficvision-${prediction.class_id}-${Date.now()}.json`;
    a.click();

    URL.revokeObjectURL(url);
    pushToast("Result exported", "success");
  }

  function clearHistory() {
    setHistory([]);
    saveHistory([]);
    pushToast("History cleared", "info");
  }

  const confidence = prediction
    ? Math.max(
        0,
        Math.min(
          100,
          Number(
            prediction.confidence_percentage ??
              Number(prediction.confidence || 0) * 100
          )
        )
      )
    : 0;

  const confidenceLabel =
    confidence >= 90
      ? "Very confident"
      : confidence >= 70
      ? "Good confidence"
      : "Needs verification";

  // =========================================
  // RENDER
  // =========================================

  return (
    <div className="app-shell">
      {/* MOBILE OVERLAY */}

      {sidebarOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
          aria-hidden
        />
      )}

      {/* SIDEBAR */}

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <TrafficCone size={25} />
          </div>

          <div>
            <h2>TrafficVision</h2>
            <span>AI RECOGNITION</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-item ${activeNav === "recognition" ? "active" : ""}`}
            onClick={() => navigateTo("recognition")}
          >
            <Scan size={19} />
            <span>Sign Recognition</span>
          </button>

          <button
            type="button"
            className={`nav-item ${activeNav === "ai" ? "active" : ""}`}
            onClick={() => navigateTo("ai")}
          >
            <BrainCircuit size={19} />
            <span>AI Explanation</span>
            <span className="nav-tag">AI</span>
          </button>

          <button
            type="button"
            className={`nav-item ${activeNav === "history" ? "active" : ""}`}
            onClick={() => {
              setActiveNav("history");
              setSidebarOpen(false);
            }}
          >
            <History size={19} />
            <span>History</span>
            {history.length > 0 && (
              <span className="nav-count">{history.length}</span>
            )}
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <div className="connection-heading">
              <span className="connection-dot" />
              Backend status
            </div>

            <div className="connection-status">
              {apiStatus === "connected" && (
                <>
                  <Wifi size={15} />
                  <span>Connected</span>
                </>
              )}

              {apiStatus === "disconnected" && (
                <>
                  <WifiOff size={15} />
                  <span>Disconnected</span>
                </>
              )}

              {apiStatus === "checking" && (
                <>
                  <LoaderCircle size={15} className="spin" />
                  <span>Checking...</span>
                </>
              )}
            </div>

            {apiStatus === "connected" && apiLatency !== null && (
              <div className="connection-meta">
                <span>Response time</span>
                <strong>{apiLatency} ms</strong>
              </div>
            )}

            {lastChecked && (
              <div className="connection-last-checked">
                Last checked: {lastChecked.toLocaleTimeString()}
              </div>
            )}

            <button
              className="refresh-button"
              onClick={() => checkAPI(true)}
              type="button"
              disabled={checkingAPI}
            >
              <RefreshCw
                size={13}
                className={checkingAPI ? "spin" : ""}
              />

              {checkingAPI
                ? "Checking connection..."
                : "Refresh connection"}
            </button>
          </div>

          <div className="sidebar-footer">
            <ShieldCheck size={16} />
            <span>Powered by ResNet50</span>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={20} />
            </button>

            <div>
              <div className="breadcrumb">
                Workspace <span>/</span>{" "}
                {activeNav === "history"
                  ? "History"
                  : activeNav === "ai"
                  ? "AI Explanation"
                  : "Recognition"}
              </div>

              <h1>
                {activeNav === "history"
                  ? "Prediction History"
                  : "Traffic Sign Recognition"}
              </h1>

              <p>
                {activeNav === "history"
                  ? "Review recent classifications stored on this device."
                  : "Intelligent road sign detection powered by deep learning."}
              </p>
            </div>
          </div>

          <div className="topbar-status">
            <span
              className={`status-indicator ${
                apiStatus === "connected"
                  ? "online"
                  : apiStatus === "disconnected"
                  ? "offline"
                  : ""
              }`}
            />

            {apiStatus === "connected"
              ? "System operational"
              : apiStatus === "disconnected"
              ? "Backend unavailable"
              : "Connecting"}
          </div>
        </header>

        {/* HISTORY VIEW */}

        {activeNav === "history" ? (
          <section className="history-panel panel">
            <div className="panel-heading">
              <div>
                <div className="step-label">LOCAL STORAGE</div>
                <h2>Recent predictions</h2>
                <p>
                  Last {MAX_HISTORY} results are kept in your browser.
                  Images are not stored.
                </p>
              </div>

              {history.length > 0 && (
                <button
                  type="button"
                  className="ghost-button"
                  onClick={clearHistory}
                >
                  Clear history
                </button>
              )}
            </div>

            {history.length === 0 ? (
              <div className="empty-results">
                <div className="empty-icon">
                  <History size={34} />
                </div>
                <h3>No history yet</h3>
                <p>
                  Identify a traffic sign to start building your local history.
                </p>
              </div>
            ) : (
              <div className="history-list">
                {history.map((item) => (
                  <div key={item.id} className="history-item">
                    <div className="history-main">
                      <strong>{item.class}</strong>
                      <span className="history-meta">
                        Class {item.class_id} ·{" "}
                        {Number(item.confidence).toFixed(1)}% ·{" "}
                        {new Date(item.timestamp).toLocaleString()}
                      </span>

                      {item.fileName && (
                        <span className="history-file">
                          {item.fileName}
                        </span>
                      )}
                    </div>

                    <div
                      className={`history-confidence ${
                        item.confidence < 70 ? "warning" : ""
                      }`}
                    >
                      {Number(item.confidence).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        ) : (
          <>
            {/* STAT CARDS */}

            <section className="stats-grid">
              <div className="stat-card">
                <div className="stat-icon purple">
                  <BrainCircuit size={21} />
                </div>
                <div>
                  <span>AI MODEL</span>
                  <h3>ResNet50</h3>
                  <p>Deep learning architecture</p>
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-icon teal">
                  <Scan size={21} />
                </div>
                <div>
                  <span>SUPPORTED CLASSES</span>
                  <h3>{apiClasses}</h3>
                  <p>GTSRB traffic sign categories</p>
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-icon orange">
                  <Zap size={21} />
                </div>
                <div>
                  <span>AI EXPLANATIONS</span>
                  <h3>Groq AI</h3>
                  <p>On-demand sign interpretation</p>
                </div>
              </div>
            </section>

            {/* WORKSPACE */}

            <section className="workspace-grid">
              {/* UPLOAD PANEL */}

              <div className="panel upload-panel" ref={uploadPanelRef}>
                <div className="panel-heading">
                  <div>
                    <div className="step-label">STEP 01</div>
                    <h2>Upload an image</h2>
                    <p>Select a clear traffic sign image.</p>
                  </div>

                  <div className="panel-icon">
                    <CloudUpload size={21} />
                  </div>
                </div>

                {!preview ? (
                  <div
                    className={`drop-zone ${dragging ? "dragging" : ""}`}
                    onDragOver={(event) => {
                      event.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={handleDrop}
                    onClick={() => inputRef.current?.click()}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        inputRef.current?.click();
                      }
                    }}
                  >
                    <div className="upload-icon">
                      <Upload size={29} />
                    </div>

                    <h3>Drop your image here</h3>
                    <p>
                      or <span>browse files</span> from your device
                    </p>

                    <div className="file-formats">
                      <span>JPG</span>
                      <span>PNG</span>
                      <span>WEBP</span>
                      <span>MAX 10 MB</span>
                    </div>
                  </div>
                ) : (
                  <div className="preview-container">
                    <div className="preview-toolbar">
                      <div>
                        <FileImage size={16} />
                        <span>{file.name}</span>
                      </div>

                      <button
                        type="button"
                        className="remove-button"
                        onClick={removeImage}
                        aria-label="Remove image"
                      >
                        <X size={17} />
                      </button>
                    </div>

                    <div className="image-preview">
                      <img src={preview} alt="Uploaded traffic sign" />
                      <div className="image-overlay">
                        <ImageIcon size={15} />
                        Image ready for analysis
                      </div>
                    </div>

                    <div className="file-info">
                      <span>Image size</span>
                      <strong>
                        {(file.size / 1024).toFixed(1)} KB
                      </strong>
                    </div>
                  </div>
                )}

                <input
                  ref={inputRef}
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  hidden
                  onChange={handleInputChange}
                />

                {error && (
                  <div className="error-message">
                    <CircleAlert size={17} />
                    <span>{error}</span>
                    <button
                      type="button"
                      className="retry-inline"
                      onClick={identifySign}
                      disabled={!file || predicting}
                    >
                      Retry
                    </button>
                  </div>
                )}

                <div className="option-row">
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={autoExplain}
                      onChange={(e) => setAutoExplain(e.target.checked)}
                    />
                    Auto-generate AI explanation after prediction
                  </label>
                </div>

                <button
                  type="button"
                  className="primary-button"
                  onClick={identifySign}
                  disabled={
                    !file ||
                    predicting ||
                    apiStatus === "disconnected"
                  }
                >
                  {predicting ? (
                    <>
                      <LoaderCircle size={19} className="spin" />
                      Analyzing image...
                    </>
                  ) : (
                    <>
                      <Scan size={19} />
                      Identify Traffic Sign
                      <ArrowRight size={17} />
                    </>
                  )}
                </button>

                <div className="upload-note">
                  <ShieldCheck size={15} />
                  Your image is processed by your recognition API.
                </div>
              </div>

              {/* RESULTS PANEL */}

              <div className="panel result-panel">
                <div className="panel-heading">
                  <div>
                    <div className="step-label">STEP 02</div>
                    <h2>Recognition results</h2>
                    <p>Your model&apos;s prediction will appear here.</p>
                  </div>

                  <div className="panel-icon">
                    <Activity size={21} />
                  </div>
                </div>

                {!prediction && !predicting ? (
                  <div className="empty-results">
                    <div className="empty-icon">
                      <Gauge size={34} />
                    </div>
                    <h3>Waiting for analysis</h3>
                    <p>
                      Upload a traffic sign image and click identify to see
                      the predicted class and confidence score.
                    </p>
                    <div className="empty-hint">
                      <Sparkles size={15} />
                      AI-powered recognition
                    </div>
                  </div>
                ) : predicting ? (
                  <div className="analyzing-state">
                    <div className="scan-animation">
                      <Scan size={48} />
                      <div className="scan-line" />
                    </div>
                    <h3>Analyzing traffic sign</h3>
                    <p>
                      ResNet50 is processing your image. Please wait...
                    </p>
                    <div className="loading-track">
                      <div className="loading-progress" />
                    </div>
                  </div>
                ) : (
                  <div className="prediction-content">
                    <div className="success-label">
                      <CheckCircle2 size={16} />
                      PREDICTION SUCCESSFUL
                    </div>

                    <div className="prediction-name-card">
                      <span>DETECTED TRAFFIC SIGN</span>
                      <h2>{prediction.class}</h2>
                      <div className="class-id">
                        CLASS ID: {prediction.class_id}
                      </div>
                    </div>

                    <div className="confidence-section">
                      <div className="confidence-header">
                        <div>
                          <span>MODEL CONFIDENCE</span>
                          <h3>{confidence.toFixed(2)}%</h3>
                        </div>

                        <div
                          className={`confidence-badge ${
                            confidence < 70 ? "warning" : ""
                          }`}
                        >
                          {confidenceLabel}
                        </div>
                      </div>

                      <div className="confidence-track">
                        <div
                          className="confidence-fill"
                          style={{ width: `${confidence}%` }}
                        />
                      </div>

                      <div className="confidence-scale">
                        <span>0%</span>
                        <span>50%</span>
                        <span>100%</span>
                      </div>
                    </div>

                    {confidence < 70 && (
                      <div className="warning-message">
                        <CircleAlert size={17} />
                        Low confidence. Verify the traffic sign manually.
                      </div>
                    )}

                    <div className="result-actions">
                      <button
                        type="button"
                        className="secondary-button"
                        onClick={downloadResult}
                      >
                        <Download size={15} />
                        Export JSON
                      </button>

                      <button
                        type="button"
                        className="secondary-button"
                        onClick={() => generateExplanation()}
                        disabled={explaining}
                      >
                        <Sparkles size={15} />
                        Explain
                      </button>
                    </div>

                    <div className="result-footer">
                      <CheckCircle2 size={16} />
                      Classification completed successfully
                    </div>
                  </div>
                )}
              </div>
            </section>

            {/* AI EXPLANATION */}

            <section className="ai-panel" ref={aiPanelRef}>
              <div className="ai-panel-content">
                <div className="ai-heading">
                  <div className="ai-icon">
                    <Sparkles size={23} />
                  </div>

                  <div>
                    <div className="step-label">
                      STEP 03 · OPTIONAL
                    </div>
                    <h2>AI Traffic Sign Explanation</h2>
                    <p>
                      Understand what the sign means and how drivers should
                      respond.
                    </p>
                  </div>
                </div>

                <div className="ai-action">
                  <button
                    type="button"
                    className="ai-button"
                    disabled={!prediction || explaining}
                    onClick={() => generateExplanation()}
                  >
                    {explaining ? (
                      <>
                        <LoaderCircle size={18} className="spin" />
                        Generating...
                      </>
                    ) : (
                      <>
                        <Sparkles size={18} />
                        Generate AI Explanation
                      </>
                    )}
                  </button>

                  <span>Powered by Groq AI</span>
                </div>
              </div>

              {descriptionError && (
                <div className="error-message ai-error">
                  <CircleAlert size={17} />
                  <span>{descriptionError}</span>
                  <button
                    type="button"
                    className="retry-inline"
                    onClick={() => generateExplanation()}
                    disabled={!prediction || explaining}
                  >
                    Retry
                  </button>
                </div>
              )}

              {explaining && (
                <div className="ai-loading">
                  <LoaderCircle size={18} className="spin" />
                  Groq AI is preparing your explanation...
                </div>
              )}

              {description && (
                <div className="explanation-result">
                  <div className="explanation-title">
                    <BrainCircuit size={19} />
                    AI-generated explanation

                    <button
                      type="button"
                      className="icon-button"
                      onClick={copyDescription}
                      title="Copy explanation"
                      aria-label="Copy explanation"
                    >
                      <ClipboardCopy size={16} />
                    </button>
                  </div>

                  <div className="explanation-text">
                    {description.split("\n").map((line, index) => (
                      <p key={index}>{line || "\u00A0"}</p>
                    ))}
                  </div>

                  <div className="explanation-disclaimer">
                    <ShieldCheck size={16} />
                    Informational guidance only. Always follow actual traffic
                    signs and local traffic laws.
                  </div>
                </div>
              )}

              {!prediction && (
                <div className="ai-locked">
                  <BrainCircuit size={17} />
                  Identify a traffic sign first to unlock its AI explanation.
                </div>
              )}
            </section>
          </>
        )}

        {/* FOOTER */}

        <footer className="app-footer">
          <div>
            <TrafficCone size={17} />
            <span>TrafficVision AI</span>
          </div>
          <span>Box Theory · FastAPI · Groq AI</span>
        </footer>
      </main>

      {/* TOASTS */}

      <div className="toast-stack" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast toast-${t.type}`}>
            {t.type === "success" && <CheckCircle2 size={16} />}
            {t.type === "error" && <CircleAlert size={16} />}
            {t.type === "info" && <Settings size={16} />}
            <span>{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
