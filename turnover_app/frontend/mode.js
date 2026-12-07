/* Reads the version of the website from the server (APP_MODE = uat or production).
   The UAT version shows the acknowledgement window and the UAT form buttons.
   The production version hides every UAT element. */
window.appModeReady = (async function () {
  const base = (location.protocol === "file:") ? "http://localhost:7860" : location.origin;
  let mode = "uat";
  try {
    const res = await fetch(base + "/api/config");
    if (res.ok) mode = (await res.json()).mode;
  } catch (e) { /* the server cannot be reached, so the UAT version is shown */ }
  if (mode === "uat") document.documentElement.classList.add("mode-uat");
  window.appMode = mode;
  return mode;
})();
