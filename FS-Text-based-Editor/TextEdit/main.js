// FS Text-based Editor - DaVinci Resolve Workflow Integration plugin.
// Starts the local Python helper (server/server.py) and shows its UI in a Resolve window.
const { app, BrowserWindow, desktopCapturer, dialog, ipcMain, shell } = require("electron");
const { spawn, spawnSync, execSync } = require("child_process");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");

const PORT = 47615;
const URL = `http://127.0.0.1:${PORT}/`;
const HOME = path.join(os.homedir(), ".resolve-text-edit");
const SERVER = path.join(__dirname, "server", "server.py");
const BUILD = fs.readFileSync(path.join(__dirname, "VERSION"), "utf8").trim();
let win = null;
let proc = null;

function pythonPath() {
  const venv = process.platform === "win32"
    ? path.join(HOME, "venv", "Scripts", "python.exe")
    : path.join(HOME, "venv", "bin", "python3");
  return fs.existsSync(venv) ? venv : (process.platform === "win32" ? "python" : "python3");
}

// What's answering on our port: null if nothing, else { build } (build is undefined for old helpers).
function helperInfo() {
  return new Promise((resolve) => {
    const req = http.get({ host: "127.0.0.1", port: PORT, path: "/api/ping", headers: { "X-TextEdit": "1" } }, (res) => {
      let body = "";
      res.on("data", (c) => (body += c));
      res.on("end", () => {
        if (res.statusCode !== 200) return resolve(null);
        try { resolve(JSON.parse(body)); } catch (e) { resolve({}); }
      });
    });
    req.on("error", () => resolve(null));
    req.setTimeout(800, () => { req.destroy(); resolve(null); });
  });
}

// Stop whatever holds our port: a helper left behind by an earlier version.
function stopOldHelper() {
  try {
    if (process.platform === "win32") {
      const out = execSync("netstat -ano -p tcp", { encoding: "utf8", windowsHide: true });
      const pids = new Set();
      for (const line of out.split(/\r?\n/)) {
        const f = line.trim().split(/\s+/);
        // listening sockets have a foreign address ending ":0" (the state word is translated on some Windows languages)
        if (f.length >= 5 && f[0].toUpperCase() === "TCP" && f[1].endsWith(`:${PORT}`) && /:0$/.test(f[2])) pids.add(f[f.length - 1]);
      }
      for (const pid of pids) spawnSync("taskkill", ["/PID", pid, "/T", "/F"], { windowsHide: true });
    } else {
      const out = execSync(`lsof -ti tcp:${PORT} -sTCP:LISTEN`, { encoding: "utf8" });
      out.split(/\s+/).filter(Boolean).forEach((pid) => { try { process.kill(Number(pid), "SIGTERM"); } catch (e) {} });
    }
  } catch (e) { /* nothing listening */ }
}

// If the helper stops on its own (a crash in a library it uses, say), start it again and tell the
// panel, rather than leave the panel showing the last thing it heard. A few restarts at most: if
// it keeps stopping, the log has the reason, and the panel says so.
let restarts = [];
function startServer(restarted) {
  fs.mkdirSync(HOME, { recursive: true });
  const logPath = path.join(HOME, "server.log");
  const log = fs.openSync(logPath, "a");
  const env = { ...process.env, PYTHONUNBUFFERED: "1" };
  if (restarted) env.TEXTEDIT_RESTARTED = String(restarted);
  const me = spawn(pythonPath(), [SERVER, "--parent-pid", String(process.pid)], {
    cwd: path.dirname(SERVER),
    stdio: ["ignore", log, log],
    windowsHide: true,
    env,
  });
  proc = me;
  me.on("error", () => { if (proc === me) proc = null; });
  me.on("exit", (code, signal) => {
    if (proc !== me) return;  // stopped on purpose (stopServer clears proc first)
    proc = null;
    try { fs.appendFileSync(logPath, `${new Date().toTimeString().slice(0, 8)} [main] the helper stopped unexpectedly (exit code ${code}${signal ? ", " + signal : ""})\n`); } catch (e) {}
    const now = Date.now();
    restarts = restarts.filter((t) => now - t < 5 * 60 * 1000);
    if (restarts.length >= 3) return;  // keeps stopping: leave it, the panel shows it can't connect
    restarts.push(now);
    setTimeout(() => { if (!proc) startServer(code === null ? signal || "crash" : `exit code ${code}`); }, 1000);
  });
}

function stopServer() {
  if (!proc) return;
  const p = proc;
  proc = null;  // first: stopping it on purpose isn't a crash to recover from
  try {
    // On Windows the venv's python.exe is a launcher with the real Python as a child: stop the whole tree.
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(p.pid), "/T", "/F"], { windowsHide: true });
    else p.kill();
  } catch (e) {}
}

function page(title, body) {
  const html = `<body style="background:#1c1d20;color:#dedbd3;font:13px/1.6 system-ui,sans-serif;padding:28px;max-width:56ch">
    <strong style="font-size:14px">${title}</strong><p>${body}</p></body>`;
  return "data:text/html;charset=utf-8," + encodeURIComponent(html);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function createWindow() {
  win = new BrowserWindow({
    width: 900, height: 720, minWidth: 420, minHeight: 320,
    backgroundColor: "#1c1d20", title: "FS Text-based Editor",
    webPreferences: { contextIsolation: true, nodeIntegration: false, preload: path.join(__dirname, "preload.js") },
  });
  win.loadURL(page("Starting FS Text-based Editor…", "Loading the transcript engine."));
  let info = await helperInfo();
  if (info && info.build !== BUILD) {
    stopOldHelper();  // an older helper is still running: replace it with this version's
    for (let i = 0; i < 20 && (await helperInfo()); i++) await sleep(150);
    info = null;
  }
  if (!info) startServer();
  for (let i = 0; i < 60; i++) {
    const now = await helperInfo();
    if (now && now.build === BUILD) { if (win) win.loadURL(URL); return; }
    await sleep(500);
  }
  if (win) win.loadURL(page("FS Text-based Editor couldn’t start",
    `The Python helper didn’t respond. Run the install script from the plugin folder, then reopen this window. ` +
    `Details are in ${path.join(HOME, "server.log")}.`));
}

// Restart the helper (the panel's "Restart the helper" button, when a job has stopped making progress).
ipcMain.handle("te-restart-helper", async () => {
  stopServer();
  stopOldHelper();  // anything still holding the port
  for (let i = 0; i < 20 && (await helperInfo()); i++) await sleep(150);
  startServer();
  for (let i = 0; i < 60; i++) {
    const now = await helperInfo();
    if (now && now.build === BUILD) { if (win) win.loadURL(URL); return { ok: true }; }
    await sleep(500);
  }
  return { error: `The helper didn't come back. Close and reopen this window; details are in ${path.join(HOME, "server.log")}.` };
});

// A link in the Instructions (https only), opened in the user's browser.
ipcMain.handle("te-open-link", async (e, url) => {
  if (typeof url === "string" && /^https:\/\/[\w.-]+\//.test(url)) await shell.openExternal(url);
  return true;
});

// A folder chosen in the system's own folder picker (Export data / Import data): its path, or null.
ipcMain.handle("te-choose-folder", async (e, opts) => {
  const o = opts || {};
  const r = await dialog.showOpenDialog(win || undefined, {
    title: String(o.title || "Choose a folder"),
    buttonLabel: String(o.button || "Choose"),
    defaultPath: app.getPath(o.start === "documents" ? "documents" : "desktop"),
    properties: ["openDirectory", "createDirectory"],
  });
  return r.canceled || !r.filePaths.length ? null : r.filePaths[0];
});

// Windows and displays the panel can show live: Resolve's window, or a monitor with Video Clean Feed.
ipcMain.handle("te-capture-sources", async () => {
  if (!desktopCapturer || !desktopCapturer.getSources) return { error: "This version of Resolve's plugin system can't capture windows." };
  try {
    const list = await desktopCapturer.getSources({ types: ["window", "screen"], thumbnailSize: { width: 320, height: 180 } });
    return {
      sources: list
        .filter((s) => s.name !== "FS Text-based Editor")
        .map((s) => ({ id: s.id, name: s.name, screen: s.id.startsWith("screen:"), thumb: s.thumbnail.toDataURL() })),
    };
  } catch (e) {
    return { error: String(e && e.message || e) };
  }
});

app.whenReady().then(createWindow);
app.on("window-all-closed", () => {
  stopServer();
  app.quit();
});
app.on("will-quit", stopServer);
