const MAX_START_DRIFT_SECONDS = 0.035;
const MEDIA_TIMEOUT_MS = 10_000;

function waitForMedia(video, event, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const ready = () => finish();
    const failed = () => finish(new Error("The RGB reference clip could not load."));
    const aborted = () => finish(signal.reason);
    const timer = setTimeout(() => finish(new Error("The RGB clip did not buffer.")), MEDIA_TIMEOUT_MS);

    function finish(error) {
      clearTimeout(timer);
      video.removeEventListener(event, ready);
      video.removeEventListener("error", failed);
      signal.removeEventListener("abort", aborted);
      if (error) reject(error);
      else resolve();
    }

    video.addEventListener(event, ready, { once: true });
    video.addEventListener("error", failed, { once: true });
    signal.addEventListener("abort", aborted, { once: true });
    if (video.error) failed();
  });
}

export function mediaProgress(time, first, last) {
  if (!(last > first)) throw new RangeError("The RGB clip has an empty execution interval.");
  return Math.min(1, Math.max(0, (time - first) / (last - first)));
}

export function createRgbPlayer(video, { onStart, onTime, onFinish }) {
  let owner = 0;
  let cancelPlayback;
  let clip;
  let pending;

  function preload(asset, signal) {
    signal.throwIfAborted();
    if (clip?.asset === asset) return Promise.resolve();
    if (pending?.asset === asset && pending.signal === signal) return pending.ready;

    // Some static hosts return 200 for Range requests. Decode a complete
    // selected clip so a later stage can seek before the RGB becomes visible.
    const request = { asset, signal };
    pending = request;
    const download = AbortSignal.any([signal, AbortSignal.timeout(MEDIA_TIMEOUT_MS)]);
    request.ready = fetch(`assets/${asset}`, { signal: download })
      .then(response => {
        if (!response.ok) throw new Error("The RGB reference clip could not load.");
        return response.blob();
      })
      .then(blob => {
        signal.throwIfAborted();
        if (pending !== request) throw new DOMException("RGB clip superseded", "AbortError");
        const url = URL.createObjectURL(blob);
        video.pause();
        video.preload = "auto";
        video.src = url;
        if (clip) URL.revokeObjectURL(clip.url);
        clip = { asset, url };
      })
      .finally(() => {
        if (pending === request) pending = undefined;
      });
    // The run starts fetching in parallel with segmentation. Execution awaits
    // the same promise and reports any error before it exposes the video.
    request.ready.catch(() => {});
    return request.ready;
  }

  function hide() {
    owner++;
    cancelPlayback?.(new DOMException("RGB view changed", "AbortError"));
    video.pause();
    video.hidden = true;
  }

  async function play(asset, first, last, duration, signal, draw, maxPlaybackRate = 3) {
    signal.throwIfAborted();
    const token = ++owner;
    cancelPlayback?.(new DOMException("RGB playback superseded", "AbortError"));
    await preload(asset, signal);
    if (video.readyState < 1) await waitForMedia(video, "loadedmetadata", signal);
    signal.throwIfAborted();
    if (token !== owner) throw new DOMException("RGB view changed", "AbortError");
    video.pause();
    const continuing = !video.hidden && clip.completedAt === first;
    clip.completedAt = undefined;
    // Keep the displayed frame between consecutive intervals of the same clip.
    if (!continuing && (video.seeking || Math.abs(video.currentTime - first) > MAX_START_DRIFT_SECONDS)) {
      video.hidden = true;
      const seeking = waitForMedia(video, "seeked", signal);
      video.currentTime = first;
      await seeking;
    }
    signal.throwIfAborted();
    if (token !== owner) throw new DOMException("RGB view changed", "AbortError");
    if (!continuing && Math.abs(video.currentTime - first) > MAX_START_DRIFT_SECONDS) {
      throw new Error("The RGB clip could not seek to the execution interval.");
    }
    if (video.readyState < 2) await waitForMedia(video, "canplay", signal);
    signal.throwIfAborted();
    if (token !== owner) throw new DOMException("RGB view changed", "AbortError");
    const end = Math.min(last, video.duration);
    mediaProgress(first, first, end);
    draw(0);
    onStart();
    onTime(first);
    video.hidden = false;
    video.playbackRate = Math.max(.25, Math.min(maxPlaybackRate, (end - first) * 1000 / Math.max(duration, 1)));
    try {
      await video.play();
      signal.throwIfAborted();
      if (token !== owner) throw new DOMException("RGB view changed", "AbortError");
      await new Promise((resolve, reject) => {
        let frame;
        let previousTime = video.currentTime;
        let lastAdvance = performance.now();

        function finish(error) {
          cancelAnimationFrame(frame);
          signal.removeEventListener("abort", abort);
          if (cancelPlayback === finish) cancelPlayback = undefined;
          if (error) reject(error);
          else resolve();
        }

        const abort = () => finish(signal.reason);
        const tick = (now) => {
          const time = Math.min(end, video.currentTime);
          if (time > previousTime) {
            previousTime = time;
            lastAdvance = now;
          }
          try {
            const progress = video.ended ? 1 : mediaProgress(time, first, end);
            draw(progress * duration);
            onTime(time);
            if (progress === 1) {
              video.pause();
              clip.completedAt = end;
              finish();
            }
            else if (now - lastAdvance > MEDIA_TIMEOUT_MS) finish(new Error("RGB playback stalled during execution."));
            else frame = requestAnimationFrame(tick);
          } catch (error) {
            finish(error);
          }
        };

        cancelPlayback = finish;
        signal.addEventListener("abort", abort, { once: true });
        frame = requestAnimationFrame(tick);
      });
      if (token === owner) onFinish(false);
    } catch (error) {
      if (token === owner) onFinish(true);
      throw error;
    } finally {
      if (token === owner) video.pause();
    }
  }

  return { preload, play, hide };
}
