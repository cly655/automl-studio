/* AutoML Studio 前端交互：拖拽上传、加载状态、目标分布联动。 */

(function () {
  "use strict";

  /* ------------------------------ 深色模式 ------------------------------ */

  var themeToggle = document.getElementById("themeToggle");
  var themeLabel = themeToggle ? themeToggle.querySelector(".theme-label") : null;

  function applyTheme(theme) {
    if (theme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    if (themeLabel) themeLabel.textContent = theme === "dark" ? "浅色" : "深色";
  }

  try {
    applyTheme(localStorage.getItem("automl-theme") === "dark" ? "dark" : "light");
  } catch (error) {
    applyTheme("light");
  }

  if (themeToggle) {
    themeToggle.addEventListener("click", function () {
      var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try {
        localStorage.setItem("automl-theme", next);
      } catch (error) {}
    });
  }

  var overlay = document.getElementById("loadingOverlay");
  var loadingText = document.getElementById("loadingText");
  var cycleTimer = null;

  function showLoading(message) {
    if (!overlay) return;
    overlay.hidden = false;
    document.body.style.overflow = "hidden";
    var messages = [message || "正在处理，请稍候…"];
    // 训练耗时较长，轮换提示让用户知道后台在做什么
    if (messages[0].indexOf("交叉验证") !== -1) {
      messages = messages.concat([
        "正在清洗数值与类别特征…",
        "正在进行 5 折交叉验证…",
        "正在拟合最佳模型并计算特征重要性…"
      ]);
    }
    var index = 0;
    if (loadingText) loadingText.textContent = messages[0];
    clearInterval(cycleTimer);
    if (messages.length > 1) {
      cycleTimer = setInterval(function () {
        index = (index + 1) % messages.length;
        if (loadingText) loadingText.textContent = messages[index];
      }, 2400);
    }
  }

  function hideLoading() {
    if (!overlay) return;
    overlay.hidden = true;
    document.body.style.overflow = "";
    clearInterval(cycleTimer);
  }

  window.addEventListener("pageshow", hideLoading);

  // 关闭提示条
  document.addEventListener("click", function (event) {
    var button = event.target.closest(".flash-close");
    if (!button) return;
    var flash = button.closest(".flash");
    if (flash) flash.remove();
  });

  // 所有带 data-loading 的表单提交时显示遮罩
  document.addEventListener("submit", function (event) {
    var form = event.target;
    if (!(form instanceof HTMLFormElement)) return;
    if (event.defaultPrevented) return;
    if (!form.hasAttribute("data-loading")) return;

    if (form.id === "uploadForm") {
      var input = document.getElementById("fileInput");
      var error = document.getElementById("uploadError");
      if (input && input.files.length === 0) {
        event.preventDefault();
        if (error) error.hidden = false;
        return;
      }
      if (error) error.hidden = true;
    }

    showLoading(form.getAttribute("data-loading-text") || "正在处理，请稍候…");
  });

  /* ------------------------------ 首页上传 ------------------------------ */

  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("fileInput");
  var fileMeta = document.getElementById("fileMeta");

  function humanSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1024 / 1024).toFixed(2) + " MB";
  }

  function updateFileName() {
    if (!fileInput || !fileMeta) return;
    if (fileInput.files.length > 0) {
      var file = fileInput.files[0];
      fileMeta.textContent = file.name + " · " + humanSize(file.size);
      var error = document.getElementById("uploadError");
      if (error) error.hidden = true;
    } else {
      fileMeta.textContent = "";
    }
  }

  if (dropzone && fileInput) {
    fileInput.addEventListener("change", updateFileName);

    ["dragenter", "dragover"].forEach(function (name) {
      dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.add("dragging");
      });
    });

    ["dragleave", "dragend", "drop"].forEach(function (name) {
      dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.remove("dragging");
      });
    });

    dropzone.addEventListener("drop", function (event) {
      var files = event.dataTransfer && event.dataTransfer.files;
      if (!files || files.length === 0) return;
      var transfer = new DataTransfer();
      transfer.items.add(files[0]);
      fileInput.files = transfer.files;
      updateFileName();
    });
  }

  /* ---------------------------- 数据概览页联动 ---------------------------- */

  var profileRoot = document.getElementById("profile-app");
  if (!profileRoot) return;

  var dataId = profileRoot.getAttribute("data-data-id");
  var targetSelect = document.getElementById("targetSelect");
  var taskRadios = Array.prototype.slice.call(document.querySelectorAll('input[name="task"]'));
  var modelOptions = Array.prototype.slice.call(document.querySelectorAll(".model-option"));
  var distributionPanel = document.getElementById("distributionPanel");
  var distributionBadge = document.getElementById("distributionBadge");
  var taskHint = document.getElementById("taskHint");
  var trainForm = document.getElementById("trainForm");
  var trainError = document.getElementById("trainError");
  var tuneToggle = document.getElementById("tuneToggle");
  var tuneIter = document.getElementById("tuneIter");

  // 勾选超参搜索后才允许编辑迭代次数
  if (tuneToggle && tuneIter) {
    var syncTuneInput = function () {
      tuneIter.disabled = !tuneToggle.checked;
    };
    tuneToggle.addEventListener("change", syncTuneInput);
    syncTuneInput();
  }

  var inferredTask = "classification";
  var controller = null;

  function selectedTask() {
    for (var i = 0; i < taskRadios.length; i += 1) {
      if (taskRadios[i].checked) return taskRadios[i].value;
    }
    return "auto";
  }

  function effectiveTask() {
    return selectedTask() === "auto" ? inferredTask : selectedTask();
  }

  function taskName(task) {
    return task === "regression" ? "回归" : "分类";
  }

  function applyModelVisibility() {
    var task = effectiveTask();
    modelOptions.forEach(function (option) {
      var show = option.getAttribute("data-task") === task;
      option.hidden = !show;
      var box = option.querySelector('input[type="checkbox"]');
      if (!box) return;
      box.disabled = !show;
      if (show && !box.checked) box.checked = true;
      if (!show) box.checked = false;
    });
  }

  function element(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function formatNumber(value) {
    if (value === null || value === undefined) return "—";
    var number = Number(value);
    if (!isFinite(number)) return String(value);
    return number.toLocaleString("zh-CN", { maximumFractionDigits: 4 });
  }

  function renderMeta(data) {
    var meta = element("div", "dist-meta");
    if (data.task === "classification") {
      meta.appendChild(element("span", null, formatNumber(data.n_classes) + " 个类别"));
    } else {
      meta.appendChild(element("span", null, "连续数值"));
    }
    meta.appendChild(element("span", null, "有效 " + formatNumber(data.valid) + " 行"));
    meta.appendChild(element("span", null, "缺失 " + formatNumber(data.missing) + " 行"));
    return meta;
  }

  function renderClassification(data) {
    distributionPanel.innerHTML = "";
    distributionPanel.appendChild(renderMeta(data));

    var counts = data.counts || [];
    var maxCount = counts.reduce(function (peak, item) {
      return Math.max(peak, item.count);
    }, 1);

    var list = element("div", "dist-list");
    counts.forEach(function (item) {
      var row = element("div", "dist-row");
      row.appendChild(element("span", "dist-label", item.label));
      var track = element("span", "dist-track");
      var fill = element("span", "dist-fill");
      fill.style.width = Math.max(2, (item.count / maxCount) * 100).toFixed(1) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(element("span", "dist-count", formatNumber(item.count) + " · " + item.pct + "%"));
      list.appendChild(row);
    });
    distributionPanel.appendChild(list);

    if (data.note) {
      distributionPanel.appendChild(element("p", "hint", data.note));
    }
    if (data.other) {
      distributionPanel.appendChild(element("p", "hint", "其余类别合计 " + formatNumber(data.other) + " 行"));
    }
  }

  function renderRegression(data) {
    distributionPanel.innerHTML = "";
    distributionPanel.appendChild(renderMeta(data));

    var histogram = data.histogram || [];
    var chart = element("div", "histogram");
    histogram.forEach(function (bin) {
      var column = element("div", "hist-col");
      var bar = element("div", "hist-bar");
      bar.style.height = Math.max(2, bin.height) + "%";
      bar.title = bin.left + " ~ " + bin.right + "：" + bin.count + " 行";
      column.appendChild(bar);
      chart.appendChild(column);
    });
    distributionPanel.appendChild(chart);

    if (histogram.length > 0) {
      var axis = element("div", "hist-axis");
      axis.appendChild(element("span", null, formatNumber(histogram[0].left)));
      axis.appendChild(element("span", null, formatNumber(histogram[histogram.length - 1].right)));
      distributionPanel.appendChild(axis);
    }

    var stats = data.stats || {};
    var grid = element("div", "stat-mini-grid");
    [
      ["均值", stats.mean],
      ["标准差", stats.std],
      ["中位数", stats.median],
      ["最小值", stats.min],
      ["25% 分位", stats.q25],
      ["75% 分位", stats.q75],
      ["最大值", stats.max],
      ["样本数", stats.count]
    ].forEach(function (pair) {
      var box = element("div", "stat-mini");
      box.appendChild(element("span", null, pair[0]));
      box.appendChild(element("strong", null, formatNumber(pair[1])));
      grid.appendChild(box);
    });
    distributionPanel.appendChild(grid);
  }

  function updateHint(data) {
    var taskText = taskName(data.task);
    var inferredText = taskName(data.inferred_task);
    if (selectedTask() === "auto") {
      var extra = "";
      if (data.task === "classification" && data.n_classes) {
        extra = "（" + data.n_classes + " 个类别）";
      } else if (data.task === "regression" && data.stats) {
        extra = "（均值 " + formatNumber(data.stats.mean) + "）";
      }
      taskHint.textContent = "自动识别为" + taskText + "任务" + extra + "，可手动切换。";
    } else if (selectedTask() === data.inferred_task) {
      taskHint.textContent = "已手动指定为" + taskText + "任务，与自动识别结果一致。";
    } else {
      taskHint.textContent =
        "已手动指定为" + taskText + "任务；自动识别结果为" + inferredText + "，请确认是否合适。";
    }

    if (distributionBadge) {
      distributionBadge.textContent =
        data.task === "classification"
          ? "分类 · " + (data.n_classes || 0) + " 类"
          : "回归 · 连续值";
    }
  }

  function renderError(message) {
    distributionPanel.innerHTML = "";
    distributionPanel.appendChild(element("p", "form-error", message));
    if (distributionBadge) distributionBadge.textContent = "读取失败";
  }

  function loadDistribution() {
    if (!targetSelect || !targetSelect.value) return;
    if (controller) controller.abort();
    controller = new AbortController();

    distributionPanel.innerHTML = "";
    distributionPanel.appendChild(element("p", "hint", "正在读取目标列分布…"));
    if (distributionBadge) distributionBadge.textContent = "加载中";

    var url =
      "/api/target/" +
      encodeURIComponent(dataId) +
      "?target=" +
      encodeURIComponent(targetSelect.value) +
      "&task=" +
      encodeURIComponent(selectedTask());

    fetch(url, { signal: controller.signal })
      .then(function (response) {
        return response.json().then(function (data) {
          if (!response.ok) throw new Error(data.error || "读取分布失败");
          return data;
        });
      })
      .then(function (data) {
        inferredTask = data.inferred_task || data.task;
        if (data.task === "regression") {
          renderRegression(data);
        } else {
          renderClassification(data);
        }
        updateHint(data);
        applyModelVisibility();
      })
      .catch(function (error) {
        if (error.name === "AbortError") return;
        renderError(error.message || "网络请求失败");
      });
  }

  targetSelect.addEventListener("change", loadDistribution);

  taskRadios.forEach(function (radio) {
    radio.addEventListener("change", function () {
      applyModelVisibility();
      loadDistribution();
    });
  });

  if (trainForm) {
    trainForm.addEventListener("submit", function (event) {
      var checked = modelOptions.some(function (option) {
        if (option.hidden) return false;
        var box = option.querySelector('input[type="checkbox"]');
        return box && box.checked;
      });
      if (!checked) {
        event.preventDefault();
        if (trainError) trainError.hidden = false;
        return;
      }
      if (trainError) trainError.hidden = true;
    });
  }

  applyModelVisibility();
  loadDistribution();
})();
