using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace Training
{
    internal sealed class Sample
    {
        public int Epoch { get; set; }
        public long? ProcessedFens { get; set; }
        public double ValidLoss { get; set; }
        public double? MoveAccuracy { get; set; }
    }

    internal class Program
    {
        private static readonly Regex ProgressRegex = new Regex(
            @"^PROGRESS \(calc_loss\):.*?\bepoch\s+(\d+)\s*$",
            RegexOptions.Compiled | RegexOptions.CultureInvariant);

        private static readonly Regex ProcessedFensRegex = new Regex(
            @",\s*(\d+)\s+sfens,",
            RegexOptions.Compiled | RegexOptions.CultureInvariant);

        private static readonly Regex ValidLossRegex = new Regex(
            @"^\s*-\s*valid loss\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
            RegexOptions.Compiled | RegexOptions.CultureInvariant);

        private static readonly Regex MoveAccuracyRegex = new Regex(
            @"^\s*-\s*move accuracy\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)%\s*$",
            RegexOptions.Compiled | RegexOptions.CultureInvariant);

        static int Main(string[] args)
        {
            try
            {
                if (args.Length != 1)
                {
                    Console.Error.WriteLine("Usage: Training.exe <logfile>");
                    return 1;
                }

                string fileName = Path.GetFullPath(args[0]);

                if (!File.Exists(fileName))
                {
                    Console.Error.WriteLine("File not found: " + fileName);
                    return 1;
                }

                List<Sample> samples = ReadSamples(fileName);

                if (samples.Count == 0)
                {
                    Console.Error.WriteLine("No validation loss found in PROGRESS blocks.");
                    return 1;
                }

                samples = samples.OrderBy(s => s.Epoch).ToList();

                Sample best = samples.OrderBy(s => s.ValidLoss).ThenBy(s => s.Epoch).First();
                Console.WriteLine("Read {0} samples.", samples.Count);
                Console.WriteLine(BestSummary(best));

                DateTime generatedAt = DateTime.UtcNow;
                string runName = Path.GetFileNameWithoutExtension(fileName);
                string timestamp = generatedAt.ToString("yyyyMMdd-HHmmss'Z'", CultureInfo.InvariantCulture);
                string reportBase = Path.Combine(Path.GetDirectoryName(fileName), runName + "-" + timestamp);
                string outputFile = WriteReport(reportBase, BuildHtml(samples, best, runName, generatedAt));
                Console.WriteLine("Wrote HTML report: {0}", outputFile);
                return 0;
            }
            catch (Exception e)
            {
                Console.Error.WriteLine(e.Message);
                return 1;
            }
        }

        private static List<Sample> ReadSamples(string fileName)
        {
            List<Sample> samples = new List<Sample>();

            int? currentEpoch = null;
            long? currentProcessedFens = null;
            double? currentValidLoss = null;
            double? currentMoveAccuracy = null;

            foreach (string line in File.ReadLines(fileName))
            {
                Match progressMatch = ProgressRegex.Match(line);
                if (progressMatch.Success)
                {
                    if (currentEpoch.HasValue && currentValidLoss.HasValue)
                    {
                        samples.Add(new Sample
                        {
                            Epoch = currentEpoch.Value,
                            ProcessedFens = currentProcessedFens,
                            ValidLoss = currentValidLoss.Value,
                            MoveAccuracy = currentMoveAccuracy
                        });
                    }

                    currentEpoch = int.Parse(progressMatch.Groups[1].Value, CultureInfo.InvariantCulture);
                    Match fensMatch = ProcessedFensRegex.Match(line);
                    currentProcessedFens = long.TryParse(fensMatch.Groups[1].Value, NumberStyles.None,
                        CultureInfo.InvariantCulture, out long processedFens) ? (long?)processedFens : null;
                    currentValidLoss = null;
                    currentMoveAccuracy = null;
                    continue;
                }

                if (currentEpoch.HasValue)
                {
                    Match validLossMatch = ValidLossRegex.Match(line);
                    if (validLossMatch.Success)
                    {
                        currentValidLoss = double.Parse(
                            validLossMatch.Groups[1].Value,
                            CultureInfo.InvariantCulture);
                        continue;
                    }

                    Match moveAccuracyMatch = MoveAccuracyRegex.Match(line);
                    if (moveAccuracyMatch.Success)
                    {
                        currentMoveAccuracy = double.Parse(
                            moveAccuracyMatch.Groups[1].Value,
                            CultureInfo.InvariantCulture);
                    }
                }
            }

            if (currentEpoch.HasValue && currentValidLoss.HasValue)
            {
                samples.Add(new Sample
                {
                    Epoch = currentEpoch.Value,
                    ProcessedFens = currentProcessedFens,
                    ValidLoss = currentValidLoss.Value,
                    MoveAccuracy = currentMoveAccuracy
                });
            }

            return samples;
        }
        private static string BestSummary(Sample best)
        {
            return string.Format(CultureInfo.InvariantCulture,
                "Lowest validation loss: {0:R} at epoch {1}.", best.ValidLoss, best.Epoch);
        }

        private static string WriteReport(string reportBase, string html)
        {
            string temporaryFile = Path.Combine(Path.GetDirectoryName(reportBase), Path.GetRandomFileName());
            try
            {
                using (var stream = new FileStream(temporaryFile, FileMode.CreateNew))
                using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
                    writer.Write(html);

                for (int number = 1; ; number++)
                {
                    string suffix = number == 1 ? "" : "-" + number.ToString(CultureInfo.InvariantCulture);
                    string outputFile = reportBase + suffix + ".html";
                    try
                    {
                        File.Move(temporaryFile, outputFile);
                        return outputFile;
                    }
                    catch (IOException) when (File.Exists(outputFile))
                    {
                        // Another snapshot already uses this name.
                    }
                }
            }
            finally
            {
                File.Delete(temporaryFile);
            }
        }

        private static string BuildHtml(List<Sample> samples, Sample best, string runName, DateTime generatedAt)
        {
            var html = new StringBuilder();
            string title = "Vafra NNUE Training Progress · Run " + System.Net.WebUtility.HtmlEncode(runName);
            html.AppendLine("<!doctype html>");
            html.AppendLine(@"<html lang=""en"">
<head>
<meta charset=""utf-8"">
<meta name=""viewport"" content=""width=device-width, initial-scale=1"">");
            html.AppendLine("<title>" + title + "</title>");
            html.AppendLine(@"<style>
body { margin: 24px clamp(16px, 3vw, 48px); font: 16px system-ui, sans-serif; }
form { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 24px 0 8px; }
fieldset { display: flex; flex-wrap: wrap; gap: 8px; margin: 0; border: 1px solid #ccc; }
input { width: 7em; }
.chart { height: 560px; }
</style>
</head>
<body>");
            html.AppendLine("<h1>" + title + "</h1>");
            html.AppendLine("<p>Vafra, a Cfish clone · Flipped HalfKP 256x2-32-(32-1)x4 bucketed-tail architecture · Trained with a modified Nodchip trainer</p>");
            html.AppendLine("<p>Generated <time datetime=\"" + generatedAt.ToString("O", CultureInfo.InvariantCulture) +
                "\">" + generatedAt.ToString("yyyy-MM-dd HH:mm:ss 'UTC'", CultureInfo.InvariantCulture) + "</time></p>");
            html.AppendLine("<p>" + BestSummary(best) + "</p>");
            bool hasMillionFensPerEpoch = samples.Any(s => s.Epoch > 0 && s.ProcessedFens.HasValue)
                && samples.All(s => !s.ProcessedFens.HasValue || s.ProcessedFens.Value == s.Epoch * 1000000L);
            string epochAxisTitle = hasMillionFensPerEpoch ? "Epoch (1,000 epochs = 1 billion FENs processed)" : "Epoch";

            html.AppendLine(@"<form id=""epoch-range"">
  <label>Start epoch <input id=""start-epoch"" type=""number"" min=""0"" step=""10"" required></label>
  <label>End epoch <input id=""end-epoch"" type=""number"" min=""0"" step=""10"" required></label>
  <fieldset>
    <legend>Validation loss</legend>
    <label>Min <input id=""loss-min"" type=""number"" step=""any"" placeholder=""Auto""></label>
    <label>Max <input id=""loss-max"" type=""number"" step=""any"" placeholder=""Auto""></label>
  </fieldset>
  <fieldset>
    <legend>Move accuracy (%)</legend>
    <label>Min <input id=""accuracy-min"" type=""number"" min=""0"" max=""100"" step=""any"" placeholder=""Auto""></label>
    <label>Max <input id=""accuracy-max"" type=""number"" min=""0"" max=""100"" step=""any"" placeholder=""Auto""></label>
  </fieldset>
  <button type=""submit"" disabled>Apply range</button>
  <button type=""button"" id=""full-range"" disabled>Full run</button>
</form>
<p id=""range-message"" role=""status"" hidden></p>
<div id=""loss"" class=""chart""></div>
<div id=""accuracy"" class=""chart""></div>
<p id=""chart-status"" role=""status"">Loading charts…</p>
<noscript>The charts require JavaScript.</noscript>
<script src=""https://www.gstatic.com/charts/loader.js""></script>
<script>
");
            html.AppendLine("const epochAxisTitle = '" + epochAxisTitle + "';");
            html.AppendLine("const rows = [");
            foreach (Sample sample in samples)
            {
                html.AppendFormat(CultureInfo.InvariantCulture, "  [{0}, {1:R}, {2}],\n",
                    sample.Epoch, sample.ValidLoss,
                    sample.MoveAccuracy?.ToString("R", CultureInfo.InvariantCulture) ?? "null");
            }

            html.AppendLine(@"];
const chartStatus = document.getElementById('chart-status');
const form = document.getElementById('epoch-range');
const start = document.getElementById('start-epoch');
const end = document.getElementById('end-epoch');
const verticalRanges = ['loss', 'accuracy'].map(id => ({
  min: document.getElementById(id + '-min'),
  max: document.getElementById(id + '-max'),
  viewWindow: {}
}));
const reset = document.getElementById('full-range');
const message = document.getElementById('range-message');
const fullMin = Math.floor(rows[0][0] / 10) * 10;
const fullMax = Math.max(fullMin + 10, Math.ceil(rows[rows.length - 1][0] / 10) * 10);
let minEpoch = fullMin;
let maxEpoch = fullMax;
start.value = fullMin;
end.value = fullMax;

function applyRanges() {
  minEpoch = start.valueAsNumber;
  maxEpoch = end.valueAsNumber;
  for (const range of verticalRanges) {
    range.viewWindow = {};
    if (range.min.value !== '') range.viewWindow.min = range.min.valueAsNumber;
    if (range.max.value !== '') range.viewWindow.max = range.max.valueAsNumber;
  }
}

function loadUrlRanges() {
  const parameters = new URLSearchParams(window.location.search);
  function loadLimit(input, fallback) {
    const value = parameters.get(input.id);
    input.value = value ?? fallback;
    if (input.value === '' || !Number.isFinite(input.valueAsNumber) || !input.validity.valid)
      input.value = fallback;
  }

  loadLimit(start, fullMin);
  loadLimit(end, fullMax);
  if (end.valueAsNumber <= start.valueAsNumber) {
    start.value = fullMin;
    end.value = fullMax;
  }

  for (const {min, max} of verticalRanges) {
    loadLimit(min, '');
    loadLimit(max, '');
    if (min.value !== '' && max.value !== '' && max.valueAsNumber <= min.valueAsNumber) {
      min.value = '';
      max.value = '';
    }
  }

  applyRanges();
}

function drawChart(id, title, axisTitle, column, visibleRows, emptyMessage) {
  const container = document.getElementById(id);
  const valueCount = visibleRows.filter(row => row[column] !== null).length;
  container.classList.toggle('chart', valueCount > 0);
  container.textContent = valueCount ? '' : emptyMessage;
  if (!valueCount) return;

  const data = new google.visualization.DataTable();
  data.addColumn('number', 'Epoch');
  data.addColumn('number', axisTitle);
  const decimalPlaces = column === 1 ? 7 : 3;
  data.addRows(visibleRows.map(row => {
    const value = row[column];
    return [row[0], value === null ? null : { v: value, f: value.toFixed(decimalPlaces) }];
  }));

  const chart = new google.visualization.LineChart(container);
  const chartWidth = container.clientWidth;
  const leftMargin = chartWidth < 600 ? 72 : 112;
  const rightMargin = chartWidth < 600 ? 16 : 28;
  chart.draw(data, {
    chartArea: { left: leftMargin, width: Math.max(1, chartWidth - leftMargin - rightMargin) },
    title: title,
    legend: 'none',
    hAxis: { title: epochAxisTitle, format: '0', viewWindow: { min: minEpoch, max: maxEpoch } },
    vAxis: { title: axisTitle, viewWindow: verticalRanges[column - 1].viewWindow },
    colors: [column === 1 ? '#c4252d' : '#245dcc'],
    lineWidth: 2,
    pointSize: valueCount === 1 ? 4 : 0,
    interpolateNulls: false
  });
}

function drawCharts() {
  const visibleRows = rows.filter(row => row[0] >= minEpoch && row[0] <= maxEpoch);
  message.textContent = 'No recorded epochs in this range.';
  message.hidden = visibleRows.length > 0;

  drawChart('loss', 'Validation loss by epoch', 'Validation loss', 1, visibleRows, '');
  drawChart('accuracy', 'Move accuracy by epoch', 'Move accuracy (%)', 2, visibleRows,
    visibleRows.length ? 'No move accuracy recorded in this range.' : '');
  chartStatus.hidden = true;
}

if (window.google && google.charts) {
  google.charts.load('current', { packages: ['corechart'] });
  google.charts.setOnLoadCallback(function () {
    form.querySelector('button[type=submit]').disabled = false;
    reset.disabled = false;
    loadUrlRanges();

    form.addEventListener('submit', function (event) {
      event.preventDefault();
      if (end.valueAsNumber <= start.valueAsNumber) {
        end.setCustomValidity('End epoch must be greater than start epoch.');
        end.reportValidity();
        return;
      }
      const invalidRange = verticalRanges.find(({min, max}) =>
        min.value !== '' && max.value !== '' && max.valueAsNumber <= min.valueAsNumber);
      if (invalidRange) {
        invalidRange.max.setCustomValidity('Maximum must be greater than minimum.');
        invalidRange.max.reportValidity();
        return;
      }

      applyRanges();
      drawCharts();
    });

    form.addEventListener('input', function () {
      end.setCustomValidity('');
      for (const range of verticalRanges) range.max.setCustomValidity('');
    });
    reset.addEventListener('click', function () {
      end.setCustomValidity('');
      for (const range of verticalRanges) {
        range.min.value = '';
        range.max.value = '';
        range.max.setCustomValidity('');
        range.viewWindow = {};
      }
      start.value = minEpoch = fullMin;
      end.value = maxEpoch = fullMax;
      drawCharts();
    });

    drawCharts();
    window.addEventListener('resize', drawCharts);
  });
} else {
  chartStatus.textContent = 'Could not load Google Charts. Check your internet connection.';
}
</script>
</body>
</html>");
            return html.ToString();
        }
    }
}
