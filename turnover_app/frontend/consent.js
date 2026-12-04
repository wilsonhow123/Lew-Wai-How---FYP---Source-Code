/* Acknowledgement: the tester must agree before using the prediction page.
   The answer is kept in the browser (localStorage), so it is asked only once on each device. */
(function () {
  const KEY = "uat_consent";
  const overlay = document.getElementById("consent");
  const page = document.querySelector("main");

  function agreed() {
    try { return !!localStorage.getItem(KEY); } catch (e) { return false; }
  }

  function open() {
    overlay.classList.remove("hidden");
    document.body.style.overflow = "hidden";
    if (page) page.inert = true;
  }

  function close() {
    overlay.classList.add("hidden");
    document.body.style.overflow = "";
    if (page) page.inert = false;
  }

  document.getElementById("consentAgree").addEventListener("change", e => {
    document.getElementById("consentOk").disabled = !e.target.checked;
  });

  document.getElementById("consentOk").addEventListener("click", () => {
    try { localStorage.setItem(KEY, new Date().toISOString()); } catch (e) { /* storage is blocked, so it is asked again next time */ }
    close();
  });

  const download = document.getElementById("consentDownload");
  document.getElementById("consentAgree").addEventListener("change", e => {
    download.classList.toggle("disabled-link", !e.target.checked);
    download.setAttribute("aria-disabled", String(!e.target.checked));
  });
  download.addEventListener("click", e => {
    if (!document.getElementById("consentAgree").checked) { e.preventDefault(); return; }
    document.getElementById("consentOk").click();
  });

  // The window opens only in the UAT version (mode.js sets the mode)
  window.appModeReady.then(mode => { if (mode === "uat" && !agreed()) open(); });
})();
