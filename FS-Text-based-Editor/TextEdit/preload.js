// FS Text-based Editor - gives the panel page a few abilities of the app around it: listing windows and
// displays it can show live (Resolve's window, or a monitor showing Resolve's Video Clean Feed),
// restarting its helper, opening a link in the browser, and the system's folder picker. Nothing else.
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("textEditCapture", {
  sources: () => ipcRenderer.invoke("te-capture-sources"),
});

contextBridge.exposeInMainWorld("textEditHelper", {
  restart: () => ipcRenderer.invoke("te-restart-helper"),
  openLink: (url) => ipcRenderer.invoke("te-open-link", url),
  chooseFolder: (opts) => ipcRenderer.invoke("te-choose-folder", opts),
});
