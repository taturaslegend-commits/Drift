#include "engine/ml/speech/transcription/WhisperTranscriber.h"

#include "engine/ml/speech/transcription/WhisperTokenizer.h"
#include "engine/addons/AddonRegistry.h"
#include "engine/addons/PackageSearchPaths.h"
#include "engine/ml/runtime/OrtRuntime.h"
#include "core/base/Time.h"

#include <QByteArray>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocale>
#include <QRegularExpression>
#include <QSettings>
#include <QThread>
#include <QVariantMap>

#include <onnxruntime_cxx_api.h>

extern "C" {
#include <libavutil/mem.h>
#include <libavutil/tx.h>
}

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace drift {

namespace {

// Feature-extractor constants shared by every Whisper size. The mel band count is not: small
// uses 80, large-v3 and its turbo 128 (num_mel_bins in config.json).
constexpr int kSampleRate = 16000;
constexpr int kNFft = 400;
constexpr int kHop = 160;
constexpr int kNBins = kNFft / 2 + 1; // 201
constexpr int kChunkSamples = 30 * kSampleRate; // 480000
constexpr int kNFrames = 3000;

constexpr int kMaxDecodeTokens = 224;  // per 30s window
constexpr double kCompressionRatioThreshold = 2.4; // openai-whisper default
constexpr int kMaxConsecutiveRepeat = 8;

std::basic_string<ORTCHAR_T> ortPath(const QString &path)
{
#ifdef _WIN32
    return path.toStdWString();
#else
    return path.toStdString();
#endif
}

double hertzToMel(double freq)
{
    constexpr double minLogHertz = 1000.0;
    constexpr double minLogMel = 15.0;
    const double logstep = 27.0 / std::log(6.4);
    if (freq >= minLogHertz)
        return minLogMel + std::log(freq / minLogHertz) * logstep;
    return 3.0 * freq / 200.0;
}

double melToHertz(double mel)
{
    constexpr double minLogHertz = 1000.0;
    constexpr double minLogMel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= minLogMel)
        return minLogHertz * std::exp(logstep * (mel - minLogMel));
    return 200.0 * mel / 3.0;
}

// Slaney-normalized mel filterbank matching transformers.WhisperFeatureExtractor.
// Returns filters[nMel][kNBins].
std::vector<std::vector<float>> buildMelFilters(int nMel)
{
    std::vector<double> filterFreqs(nMel + 2);
    const double melMin = hertzToMel(0.0);
    const double melMax = hertzToMel(8000.0);
    for (int i = 0; i < nMel + 2; ++i) {
        const double mel = melMin + (melMax - melMin) * i / (nMel + 1);
        filterFreqs[i] = melToHertz(mel);
    }

    std::vector<double> fftFreqs(kNBins);
    for (int k = 0; k < kNBins; ++k)
        fftFreqs[k] = static_cast<double>(k) * (kSampleRate / 2.0) / (kNBins - 1);

    std::vector<std::vector<float>> filters(nMel, std::vector<float>(kNBins, 0.0f));
    for (int m = 0; m < nMel; ++m) {
        const double left = filterFreqs[m];
        const double center = filterFreqs[m + 1];
        const double right = filterFreqs[m + 2];
        const double leftDiff = center - left;
        const double rightDiff = right - center;
        const double enorm = 2.0 / (right - left); // slaney norm
        for (int k = 0; k < kNBins; ++k) {
            const double down = (fftFreqs[k] - left) / leftDiff;
            const double up = (right - fftFreqs[k]) / rightDiff;
            const double v = std::min(down, up);
            filters[m][k] = static_cast<float>(std::max(0.0, v) * enorm);
        }
    }
    return filters;
}

QString languageDisplayName(const QString &code)
{
    // Whisper uses a few non-ISO aliases.
    if (code == QLatin1String("jw"))
        return QStringLiteral("Javanese");
    if (code == QLatin1String("haw"))
        return QStringLiteral("Hawaiian");

    const QLocale::Language lang = QLocale::codeToLanguage(code);
    if (lang != QLocale::AnyLanguage)
        return QLocale::languageToString(lang);
    return code;
}

// Parse "<|en|>" -> "en" from generation_config lang_to_id keys.
QString languageCodeFromTokenName(const QString &tokenName)
{
    QString code = tokenName;
    if (code.startsWith(QLatin1String("<|")) && code.endsWith(QLatin1String("|>")))
        code = code.mid(2, code.size() - 4);
    return code;
}

bool hasWhisperModel(const QString &root)
{
    return QFile::exists(QDir(root).filePath(QStringLiteral("encoder_model_fp16.onnx")));
}

QString resolveWhisperModelDir()
{
    // DRIFT_WHISPER_MODEL_DIR still beats the choice: it is how a model under test is pointed at.
    if (qEnvironmentVariableIsEmpty("DRIFT_WHISPER_MODEL_DIR")) {
        const QString chosen = WhisperTranscriber::preferredModel();
        for (const WhisperModelInfo &model : WhisperTranscriber::installedModels()) {
            if (model.id == chosen)
                return model.dir;
        }
    }
    const QStringList roots =
        PackageSearchPaths::defaultSearchPaths(QStringLiteral("DRIFT_WHISPER_MODEL_DIR"),
                                               QStringLiteral("models/whisper-small"),
                                               QStringLiteral("whisper-model"));
    for (const QString &root : roots) {
        if (hasWhisperModel(root))
            return root;
    }
    return {};
}

QJsonObject readJsonObject(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(file.readAll()).object();
}

// lang_to_id from generation_config.json: "en" -> token id. Large-v3 adds Cantonese to small's 99.
QHash<QString, int> languageMap(const QJsonObject &generationConfig)
{
    const QJsonObject langs = generationConfig.value(QStringLiteral("lang_to_id")).toObject();
    QHash<QString, int> out;
    out.reserve(langs.size());
    for (auto it = langs.constBegin(); it != langs.constEnd(); ++it) {
        const int id = it.value().toInt(-1);
        const QString code = languageCodeFromTokenName(it.key());
        if (id >= 0 && !code.isEmpty())
            out.insert(code, id);
    }
    return out;
}

// Same metric openai-whisper uses to detect "aaaa…" / "අපි අපි අපි…" collapse.
double compressionRatio(const QString &text)
{
    const QByteArray utf8 = text.toUtf8();
    if (utf8.isEmpty())
        return 0.0;
    const QByteArray zipped = qCompress(utf8, 9);
    // qCompress prepends a 4-byte big-endian uncompressed length.
    const int compressed = std::max(1, static_cast<int>(zipped.size()) - 4);
    return static_cast<double>(utf8.size()) / static_cast<double>(compressed);
}

bool isDegenerateTranscript(const QString &text)
{
    const QString trimmed = text.trimmed();
    if (trimmed.isEmpty())
        return true;
    if (compressionRatio(trimmed) > kCompressionRatioThreshold)
        return true;

    // Catch short loops that don't always trip gzip (e.g. a few repeated words).
    const QStringList words = trimmed.split(QRegularExpression(QStringLiteral("\\s+")),
                                            Qt::SkipEmptyParts);
    if (words.size() >= 8) {
        QHash<QString, int> counts;
        int best = 0;
        for (const QString &w : words) {
            const int c = ++counts[w];
            best = std::max(best, c);
        }
        if (best * 2 >= words.size() && best >= 6)
            return true;
    }
    return false;
}

// Count <|start|> text <|end|> pairs that would become real cues (matches the segmenter).
int countClosedSegments(const std::vector<int> &generated, const WhisperTokenizer &tokenizer,
                        int timestampBegin, int eosToken)
{
    int closed = 0;
    bool open = false;
    std::vector<int> textTokens;
    for (const int tok : generated) {
        if (tok >= timestampBegin) {
            if (open && !textTokens.empty()) {
                const QString text = tokenizer.decode(textTokens).trimmed();
                if (!text.isEmpty() && !isDegenerateTranscript(text))
                    ++closed;
            }
            textTokens.clear();
            open = true; // end of one segment is start of the next
        } else if (tok != eosToken && tok < WhisperTokenizer::kTextTokenLimit) {
            textTokens.push_back(tok);
        }
    }
    return closed;
}

QString formatClock(double seconds)
{
    const int total = std::max(0, static_cast<int>(std::llround(seconds)));
    return QStringLiteral("%1:%2")
        .arg(total / 60)
        .arg(total % 60, 2, 10, QLatin1Char('0'));
}

Ort::Value floatView(const Ort::Value &src, const Ort::MemoryInfo &mem)
{
    auto info = src.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    return Ort::Value::CreateTensor<float>(mem, const_cast<float *>(src.GetTensorData<float>()),
                                           info.GetElementCount(), shape.data(), shape.size());
}

std::string presentToPast(const std::string &name)
{
    // "present.3.decoder.key" -> "past_key_values.3.decoder.key"
    const std::string prefix = "present";
    if (name.rfind(prefix, 0) == 0)
        return "past_key_values" + name.substr(prefix.size());
    return name;
}

} // namespace

struct WhisperTranscriber::Impl
{
    bool loaded = false;
    bool loadAttempted = false;
    QString error;
    QString modelDir;

    std::unique_ptr<Ort::Session> encoder;
    std::unique_ptr<Ort::Session> decoder;
    std::unique_ptr<Ort::Session> decoderPast;

    std::vector<std::string> encInNames, encOutNames;
    std::vector<std::string> decInNames, decOutNames;
    std::vector<std::string> decpInNames, decpOutNames;

    // From the model's config.json / generation_config.json: the sizes and special token ids
    // move between Whisper versions (large-v3 grew the vocabulary by one, shifting every id
    // from <|transcribe|> on).
    int nMel = 0;
    int vocab = 0;
    int sotToken = 0;        // <|startoftranscript|>
    int eosToken = 0;        // <|endoftext|>
    int transcribeToken = 0; // <|transcribe|>
    int noTimestampsToken = 0;
    int timestampBegin = 0;  // <|0.00|>

    WhisperTokenizer tokenizer;
    std::vector<std::vector<float>> melFilters;
    std::vector<float> hann;

    std::vector<char> suppressMask;      // vocab-sized, from suppress_tokens (+ no_timestamps)
    std::vector<int> beginSuppress;      // begin_suppress_tokens
    QHash<QString, int> languageByCode;  // "en" -> token id
    std::vector<int> languageTokenIds;   // values for auto-detect argmax
    std::mt19937 rng{std::random_device{}()};

    // Scratch FFT buffers (av_tx).
    AVTXContext *tx = nullptr;
    av_tx_fn txFn = nullptr;
    float *fftIn = nullptr;
    void *fftOut = nullptr; // AVComplexFloat[kNBins]

    ~Impl()
    {
        if (tx)
            av_tx_uninit(&tx);
        av_free(fftIn);
        av_free(fftOut);
    }

    bool ensureLoaded();
    bool loadModelConfig();
    void reset();
    std::vector<std::string> names(Ort::Session &s, bool inputs);
    std::vector<float> logMel(const float *pcm, int count); // returns [nMel*kNFrames]
    Ort::Value runEncoder(const std::vector<float> &mel);

    // Apply openai-whisper ApplyTimestampRules + suppress masks into a mutable logits copy,
    // then greedy- or temperature-sample the next token.
    int sampleToken(const float *logits, const std::vector<int> &generated, int minTimestamp,
                    bool firstStep, float temperature);

    // Decode one 30s encoder window; retries with rising temperature when the transcript
    // looks collapsed (high compression ratio / repeated words).
    std::vector<int> decodeWindow(Ort::Value &encHidden, const std::vector<int64_t> &prompt,
                                  const std::function<void(const QString &)> &status);
};

int WhisperTranscriber::Impl::sampleToken(const float *logits, const std::vector<int> &generated,
                                          int minTimestamp, bool firstStep, float temperature)
{
    std::vector<float> scores(static_cast<size_t>(vocab));
    std::memcpy(scores.data(), logits, sizeof(float) * static_cast<size_t>(vocab));

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    for (int v = 0; v < vocab; ++v) {
        if (suppressMask[v])
            scores[static_cast<size_t>(v)] = kNegInf;
    }

    // Timestamps must not go backward (and segments must have nonzero length).
    for (int v = timestampBegin; v < minTimestamp && v < vocab; ++v)
        scores[static_cast<size_t>(v)] = kNegInf;

    // openai-whisper ApplyTimestampRules: first sampled token must be a timestamp.
    if (firstStep) {
        for (int v = 0; v < timestampBegin; ++v)
            scores[static_cast<size_t>(v)] = kNegInf;
        for (const int t : beginSuppress) {
            if (t >= 0 && t < vocab)
                scores[static_cast<size_t>(t)] = kNegInf;
        }
    }

    // Timestamps appear in pairs except before EOS.
    // After a lone timestamp (segment start): next must be text.
    // After text then timestamp (segment end): next must be timestamp/EOS (not text).
    if (!generated.empty()) {
        const int last = generated.back();
        const bool lastWasTs = last >= timestampBegin;
        const bool penultimateWasTs =
            generated.size() < 2 || generated[generated.size() - 2] >= timestampBegin;
        if (lastWasTs) {
            if (penultimateWasTs) {
                for (int v = timestampBegin; v < vocab; ++v)
                    scores[static_cast<size_t>(v)] = kNegInf;
            } else {
                for (int v = 0; v < eosToken; ++v)
                    scores[static_cast<size_t>(v)] = kNegInf;
            }
        }
    }

    // If timestamp probability mass beats any single text token, force a timestamp.
    // Uses log-sum-exp over timestamp logits vs max text logit (same as Whisper).
    {
        float maxAll = kNegInf;
        for (int v = 0; v < vocab; ++v)
            maxAll = std::max(maxAll, scores[static_cast<size_t>(v)]);
        if (std::isfinite(maxAll)) {
            double tsSum = 0.0;
            float maxText = kNegInf;
            for (int v = 0; v < timestampBegin; ++v) {
                const float s = scores[static_cast<size_t>(v)];
                if (s > maxText)
                    maxText = s;
            }
            for (int v = timestampBegin; v < vocab; ++v) {
                const float s = scores[static_cast<size_t>(v)];
                if (std::isfinite(s))
                    tsSum += std::exp(static_cast<double>(s - maxAll));
            }
            const float tsLogprob = maxAll + static_cast<float>(std::log(std::max(tsSum, 1e-30)));
            if (tsLogprob > maxText) {
                for (int v = 0; v < timestampBegin; ++v)
                    scores[static_cast<size_t>(v)] = kNegInf;
            }
        }
    }

    if (temperature <= 0.0f) {
        int best = eosToken;
        float bestVal = kNegInf;
        for (int v = 0; v < vocab; ++v) {
            const float s = scores[static_cast<size_t>(v)];
            if (s > bestVal) {
                bestVal = s;
                best = v;
            }
        }
        return best;
    }

    // Temperature sample over finite logits.
    float maxScore = kNegInf;
    for (int v = 0; v < vocab; ++v)
        maxScore = std::max(maxScore, scores[static_cast<size_t>(v)]);
    if (!std::isfinite(maxScore))
        return eosToken;

    std::vector<double> probs(static_cast<size_t>(vocab), 0.0);
    double total = 0.0;
    for (int v = 0; v < vocab; ++v) {
        const float s = scores[static_cast<size_t>(v)];
        if (!std::isfinite(s))
            continue;
        const double p = std::exp(static_cast<double>((s - maxScore) / temperature));
        probs[static_cast<size_t>(v)] = p;
        total += p;
    }
    if (total <= 0.0)
        return eosToken;

    std::uniform_real_distribution<double> dist(0.0, total);
    double draw = dist(rng);
    for (int v = 0; v < vocab; ++v) {
        draw -= probs[static_cast<size_t>(v)];
        if (draw <= 0.0)
            return v;
    }
    return eosToken;
}

std::vector<int> WhisperTranscriber::Impl::decodeWindow(
    Ort::Value &encHidden, const std::vector<int64_t> &prompt,
    const std::function<void(const QString &)> &status)
{
    static const float kTemperatures[] = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f};

    std::vector<int> bestGenerated;
    int bestClosed = -1;
    for (const float temperature : kTemperatures) {
        if (temperature > 0.0f && status) {
            status(QStringLiteral("Difficult audio — trying another pass…"));
        }
        std::unordered_map<std::string, Ort::Value> pastKV;
        std::vector<int> generated;
        int minTimestamp = timestampBegin;
        int nextToken = eosToken;
        int repeatCount = 0;
        int lastTextToken = -1;

        {
            const int64_t idShape[2] = {1, static_cast<int64_t>(prompt.size())};
            Ort::Value idTensor = Ort::Value::CreateTensor<int64_t>(
                ort::cpuMemory(), const_cast<int64_t *>(prompt.data()), prompt.size(), idShape, 2);
            Ort::Value encView = floatView(encHidden, ort::cpuMemory());
            Ort::Value ins[2] = {std::move(idTensor), std::move(encView)};
            const char *inN[2] = {decInNames[0].c_str(), decInNames[1].c_str()};
            std::vector<const char *> outN;
            for (const auto &n : decOutNames)
                outN.push_back(n.c_str());
            auto outs =
                decoder->Run(Ort::RunOptions{nullptr}, inN, ins, 2, outN.data(), outN.size());

            const float *logits = outs[0].GetTensorMutableData<float>();
            const int last = static_cast<int>(prompt.size()) - 1;
            nextToken = sampleToken(logits + static_cast<size_t>(last) * vocab, generated,
                                    minTimestamp, true, temperature);

            for (size_t i = 1; i < decOutNames.size(); ++i)
                pastKV.emplace(presentToPast(decOutNames[i]), std::move(outs[i]));
        }

        int cachePos = static_cast<int>(prompt.size());

        for (int step = 0; step < kMaxDecodeTokens; ++step) {
            if (nextToken == eosToken)
                break;

            if (nextToken >= timestampBegin) {
                // After a segment-end timestamp (text then ts), next start must be strictly later.
                const bool closing =
                    !generated.empty() && generated.back() < timestampBegin;
                minTimestamp = closing ? nextToken + 1 : nextToken;
                repeatCount = 0;
                lastTextToken = -1;
            } else if (nextToken < timestampBegin) {
                if (nextToken == lastTextToken) {
                    ++repeatCount;
                    if (repeatCount >= kMaxConsecutiveRepeat)
                        break;
                } else {
                    lastTextToken = nextToken;
                    repeatCount = 1;
                }
            }

            generated.push_back(nextToken);

            std::vector<int64_t> idData{nextToken};
            const int64_t idShape[2] = {1, 1};
            Ort::Value idTensor =
                Ort::Value::CreateTensor<int64_t>(ort::cpuMemory(), idData.data(), 1, idShape, 2);
            std::vector<int64_t> cacheData{cachePos};
            const int64_t cacheShape[1] = {1};
            Ort::Value cacheTensor =
                Ort::Value::CreateTensor<int64_t>(ort::cpuMemory(), cacheData.data(), 1, cacheShape, 1);

            std::vector<Ort::Value> ins;
            std::vector<const char *> inN;
            ins.reserve(decpInNames.size());
            for (const std::string &name : decpInNames) {
                inN.push_back(name.c_str());
                if (name == "input_ids")
                    ins.push_back(std::move(idTensor)); // NOLINT(bugprone-use-after-move): input names are unique, moved once
                else if (name == "cache_position")
                    ins.push_back(std::move(cacheTensor)); // NOLINT(bugprone-use-after-move): input names are unique, moved once
                else
                    ins.push_back(floatView(pastKV.at(name), ort::cpuMemory()));
            }
            std::vector<const char *> outN;
            for (const auto &n : decpOutNames)
                outN.push_back(n.c_str());

            auto outs = decoderPast->Run(Ort::RunOptions{nullptr}, inN.data(), ins.data(),
                                         ins.size(), outN.data(), outN.size());

            const float *logits = outs[0].GetTensorMutableData<float>();
            nextToken = sampleToken(logits, generated, minTimestamp, false, temperature);

            for (size_t i = 1; i < decpOutNames.size(); ++i)
                pastKV.insert_or_assign(presentToPast(decpOutNames[i]), std::move(outs[i]));
            ++cachePos;
        }

        std::vector<int> textOnly;
        textOnly.reserve(generated.size());
        for (const int tok : generated) {
            if (tok >= 0 && tok < WhisperTokenizer::kTextTokenLimit)
                textOnly.push_back(tok);
        }
        const QString text = tokenizer.decode(textOnly).trimmed();
        const int closed = countClosedSegments(generated, tokenizer, timestampBegin, eosToken);
        if (closed > bestClosed) {
            bestClosed = closed;
            bestGenerated = generated;
        }

        // Empty = silence (OK). Otherwise require at least one closed timestamp pair —
        // otherwise we "accept" free-running text that the segmenter then drops (0 cues).
        const bool ok = text.isEmpty()
                        || (closed > 0 && !isDegenerateTranscript(text));
        if (ok) {
            if (temperature > 0.0f)
                qWarning() << "[whisper] accepted decode at temperature" << temperature
                           << "chars" << text.size() << "closedSegments" << closed;
            return generated;
        }

        qWarning() << "[whisper] reject decode temperature" << temperature
                   << "compression" << compressionRatio(text) << "chars" << text.size()
                   << "closedSegments" << closed << "tokens" << generated.size();
    }

    // All temperatures failed the quality bar; keep the attempt with the most closed segments.
    return bestGenerated;
}

std::vector<std::string> WhisperTranscriber::Impl::names(Ort::Session &s, bool inputs)
{
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> out;
    const size_t n = inputs ? s.GetInputCount() : s.GetOutputCount();
    for (size_t i = 0; i < n; ++i) {
        auto name = inputs ? s.GetInputNameAllocated(i, alloc) : s.GetOutputNameAllocated(i, alloc);
        out.emplace_back(name.get());
    }
    return out;
}

bool WhisperTranscriber::Impl::loadModelConfig()
{
    const QDir dir(modelDir);
    const QJsonObject config = readJsonObject(dir.filePath(QStringLiteral("config.json")));
    const QJsonObject generation = readJsonObject(dir.filePath(QStringLiteral("generation_config.json")));
    nMel = config.value(QStringLiteral("num_mel_bins")).toInt();
    vocab = config.value(QStringLiteral("vocab_size")).toInt();
    sotToken = generation.value(QStringLiteral("decoder_start_token_id")).toInt(-1);
    eosToken = generation.value(QStringLiteral("eos_token_id")).toInt(-1);
    transcribeToken = generation.value(QStringLiteral("task_to_id")).toObject()
                          .value(QStringLiteral("transcribe")).toInt(-1);
    noTimestampsToken = generation.value(QStringLiteral("no_timestamps_token_id")).toInt(-1);
    // The 1501 timestamp tokens <|0.00|>..<|30.00|> follow <|notimestamps|> directly.
    timestampBegin = noTimestampsToken + 1;
    if (nMel <= 0 || vocab <= timestampBegin || sotToken < 0 || eosToken < 0 || transcribeToken < 0
        || noTimestampsToken < 0) {
        error = QStringLiteral("Whisper model settings are missing or invalid (config.json, "
                               "generation_config.json).");
        return false;
    }

    suppressMask.assign(vocab, 0);
    suppressMask[noTimestampsToken] = 1; // always emit timestamps
    for (const QJsonValue v : generation.value(QStringLiteral("suppress_tokens")).toArray()) {
        const int t = v.toInt(-1);
        if (t >= 0 && t < vocab)
            suppressMask[t] = 1;
    }
    for (const QJsonValue v : generation.value(QStringLiteral("begin_suppress_tokens")).toArray()) {
        const int t = v.toInt(-1);
        if (t >= 0 && t < vocab)
            beginSuppress.push_back(t);
    }

    languageByCode = languageMap(generation);
    languageTokenIds.assign(languageByCode.cbegin(), languageByCode.cend());
    if (languageByCode.isEmpty()) {
        error = QStringLiteral("Failed to load Whisper language map (generation_config.json).");
        return false;
    }
    return true;
}

void WhisperTranscriber::Impl::reset()
{
    encoder.reset();
    decoder.reset();
    decoderPast.reset();
    // ensureLoaded() rebuilds these; leave nothing for it to leak or append to twice.
    if (tx)
        av_tx_uninit(&tx);
    av_freep(&fftIn);
    av_freep(&fftOut);
    beginSuppress.clear();
    languageByCode.clear();
    languageTokenIds.clear();
    loaded = false;
    loadAttempted = false;
}

bool WhisperTranscriber::Impl::ensureLoaded()
{
    // Resolved on every call so a model picked (or installed) since the last run is used
    // without a restart; a different folder than the loaded one means load afresh.
    const QString dir = resolveWhisperModelDir();
    if (loadAttempted && dir == modelDir)
        return loaded;
    reset();
    loadAttempted = true;

    modelDir = dir;
    if (modelDir.isEmpty()) {
        error = QStringLiteral("Whisper model not found. Place it in models/whisper-small "
                               "or set DRIFT_WHISPER_MODEL_DIR.");
        return false;
    }
    if (!loadModelConfig())
        return false;
    if (const auto rt = ort::ensureLoaded(); !rt) {
        error = rt.error();
        return false;
    }

    try {
        Ort::Env &ortEnv = ort::env();
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, QThread::idealThreadCount()));
        // fp16 graph fusions (SimplifiedLayerNormFusion) crash on load; disable them.
        opts.SetGraphOptimizationLevel(ORT_DISABLE_ALL);

        const QDir modelFolder(modelDir);
        encoder = std::make_unique<Ort::Session>(
            ortEnv, ortPath(modelFolder.filePath(QStringLiteral("encoder_model_fp16.onnx"))).c_str(), opts);
        decoder = std::make_unique<Ort::Session>(
            ortEnv, ortPath(modelFolder.filePath(QStringLiteral("decoder_model_fp16.onnx"))).c_str(), opts);
        decoderPast = std::make_unique<Ort::Session>(
            ortEnv,
            ortPath(modelFolder.filePath(QStringLiteral("decoder_with_past_model_fp16.onnx"))).c_str(),
            opts);

        encInNames = names(*encoder, true);
        encOutNames = names(*encoder, false);
        decInNames = names(*decoder, true);
        decOutNames = names(*decoder, false);
        decpInNames = names(*decoderPast, true);
        decpOutNames = names(*decoderPast, false);
    } catch (const Ort::Exception &e) {
        error = QStringLiteral("Failed to load Whisper model: ") + QString::fromUtf8(e.what());
        return false;
    }

    if (!tokenizer.load(QDir(modelDir).filePath(QStringLiteral("vocab.json")))) {
        error = QStringLiteral("Failed to load Whisper tokenizer (vocab.json).");
        return false;
    }

    melFilters = buildMelFilters(nMel);
    hann.resize(kNFft);
    for (int n = 0; n < kNFft; ++n)
        hann[n] = 0.5f * (1.0f - std::cos(2.0 * M_PI * n / kNFft)); // periodic Hann

    float scale = 1.0f;
    fftIn = static_cast<float *>(av_malloc(sizeof(float) * kNFft));
    fftOut = av_malloc(sizeof(float) * 2 * (kNBins + 1));
    if (av_tx_init(&tx, &txFn, AV_TX_FLOAT_RDFT, 0, kNFft, &scale, 0) < 0) {
        error = QStringLiteral("Failed to initialize FFT (av_tx).");
        return false;
    }

    loaded = true;
    return true;
}

std::vector<float> WhisperTranscriber::Impl::logMel(const float *pcm, int count)
{
    const int pad = kNFft / 2;
    std::vector<float> padded(kChunkSamples + kNFft, 0.0f);
    const int n = std::min(count, kChunkSamples);
    for (int i = 0; i < n; ++i)
        padded[pad + i] = pcm[i];
    // Reflect padding (numpy 'reflect', edge sample not repeated).
    for (int k = 1; k <= pad && k < n; ++k)
        padded[pad - k] = pcm[k];
    for (int k = 1; k <= pad && k < n; ++k)
        padded[pad + n - 1 + k] = pcm[n - 1 - k];

    auto *cout = static_cast<float *>(fftOut); // interleaved re,im
    std::vector<float> mel(static_cast<size_t>(nMel) * kNFrames, 0.0f);
    float logMax = -1e30f;

    for (int t = 0; t < kNFrames; ++t) {
        const int start = t * kHop;
        for (int i = 0; i < kNFft; ++i)
            fftIn[i] = padded[start + i] * hann[i];
        txFn(tx, cout, fftIn, sizeof(float));

        for (int m = 0; m < nMel; ++m) {
            const std::vector<float> &fil = melFilters[m];
            float acc = 0.0f;
            for (int k = 0; k < kNBins; ++k) {
                const float re = cout[2 * k];
                const float im = cout[2 * k + 1];
                acc += fil[k] * (re * re + im * im);
            }
            float v = std::log10(std::max(acc, 1e-10f));
            mel[m * kNFrames + t] = v;
            logMax = std::max(logMax, v);
        }
    }

    const float floor = logMax - 8.0f;
    for (float &v : mel)
        v = (std::max(v, floor) + 4.0f) / 4.0f;
    return mel;
}

Ort::Value WhisperTranscriber::Impl::runEncoder(const std::vector<float> &mel)
{
    const int64_t shape[3] = {1, nMel, kNFrames};
    Ort::Value in = Ort::Value::CreateTensor<float>(ort::cpuMemory(), const_cast<float *>(mel.data()),
                                                    mel.size(), shape, 3);
    const char *inName = encInNames[0].c_str();
    const char *outName = encOutNames[0].c_str();
    auto outs = encoder->Run(Ort::RunOptions{nullptr}, &inName, &in, 1, &outName, 1);
    return std::move(outs[0]);
}

// --- WhisperTranscriber ----------------------------------------------------

WhisperTranscriber::WhisperTranscriber() : d(std::make_unique<Impl>()) {}
WhisperTranscriber::~WhisperTranscriber() = default;

WhisperTranscriber &WhisperTranscriber::instance()
{
    static WhisperTranscriber s;
    return s;
}

bool WhisperTranscriber::modelPresent()
{
    return !resolveWhisperModelDir().isEmpty();
}

QList<WhisperModelInfo> WhisperTranscriber::installedModels()
{
    QList<WhisperModelInfo> out;
    for (const addon::InstalledAddon &addon : addon::installedAddons()) {
        for (const addon::InstalledProvide &provide : addon.provides) {
            if (provide.kind != QStringLiteral("whisper-model") || !hasWhisperModel(provide.root))
                continue;
            // The folder names the model ("whisper-large-v3-turbo"); the addon names the feature
            // ("Auto Captions"), which would read the same for every entry in a picker.
            QString label = QFileInfo(provide.root).fileName();
            if (label.startsWith(QLatin1String("whisper-")))
                label = QStringLiteral("Whisper ") + label.mid(8);
            out.append({addon.id, label, provide.root});
        }
    }
    return out;
}

QString WhisperTranscriber::preferredModel()
{
    return QSettings().value(QStringLiteral("whisper/model")).toString();
}

void WhisperTranscriber::setPreferredModel(const QString &addonId)
{
    QSettings().setValue(QStringLiteral("whisper/model"), addonId);
}

QString WhisperTranscriber::modelName() const
{
    return QFileInfo(d->modelDir).fileName();
}

bool WhisperTranscriber::available()
{
    return d->ensureLoaded();
}

QString WhisperTranscriber::lastError() const
{
    return d->error;
}

QVariantList WhisperTranscriber::supportedLanguages()
{
    QVariantList out;
    // Read straight from the file rather than the loaded state: this runs on the GUI thread while
    // a transcription may be loading or using the sessions on a worker.
    const QString dir = resolveWhisperModelDir();
    if (dir.isEmpty())
        return out;
    const QHash<QString, int> languages =
        languageMap(readJsonObject(QDir(dir).filePath(QStringLiteral("generation_config.json"))));

    QList<QPair<QString, QString>> entries;
    entries.reserve(languages.size());
    for (auto it = languages.constBegin(); it != languages.constEnd(); ++it)
        entries.append({it.key(), languageDisplayName(it.key())});

    std::sort(entries.begin(), entries.end(),
              [](const QPair<QString, QString> &a, const QPair<QString, QString> &b) {
                  return a.second.localeAwareCompare(b.second) < 0;
              });

    out.reserve(entries.size());
    for (const auto &entry : entries) {
        QVariantMap row;
        row.insert(QStringLiteral("code"), entry.first);
        row.insert(QStringLiteral("label"), entry.second);
        out.append(row);
    }
    return out;
}

WhisperResult WhisperTranscriber::transcribe(
    const std::vector<float> &pcm, const std::function<bool(double, const QString &)> &progress,
    const QString &languageCode, int maxWordsPerCue)
{
    WhisperResult result = transcribeSegments(pcm, progress, languageCode);
    if (result.ok) {
        // Pack into short display lines like openai-whisper's VTT writer
        // (word_timestamps + max_line_width=42, max_line_count=1), optionally capped shorter still.
        result.cues = packSubtitleCues(result.cues, 42, 1, maxWordsPerCue);
    }
    return result;
}

void WhisperTranscriber::unload()
{
    d->reset();
}

WhisperResult WhisperTranscriber::transcribeSegments(
    const std::vector<float> &pcm, const std::function<bool(double, const QString &)> &progress,
    const QString &languageCode)
{
    WhisperResult result;
    if (!d->ensureLoaded()) {
        result.error = d->error;
        return result;
    }

    const int total = static_cast<int>(pcm.size());
    if (total <= 0) {
        result.ok = true;
        return result;
    }
    const double totalSeconds = static_cast<double>(total) / kSampleRate;

    auto report = [&](double fraction, const QString &status) -> bool {
        if (!progress)
            return true;
        return progress(std::min(1.0, std::max(0.0, fraction)), status);
    };

    const QString forcedLang = languageCode.trimmed().toLower();
    const bool forceLanguage = !forcedLang.isEmpty();
    int languageToken = d->languageByCode.value(QStringLiteral("en"), 50259); // <|en|> fallback
    if (forceLanguage) {
        const auto it = d->languageByCode.constFind(forcedLang);
        if (it == d->languageByCode.constEnd()) {
            result.error = QStringLiteral("Unsupported Whisper language: %1").arg(forcedLang);
            return result;
        }
        languageToken = it.value();
    }

    int cursor = 0;
    // Every ONNX Runtime call below throws on failure (an allocation the model's activations
    // cannot get, a kernel error). Callers run this through QtConcurrent::run and drop the
    // future, where an escaping exception vanishes and the job never reports back.
    try {
        while (cursor < total) {
            const double windowStartSec = static_cast<double>(cursor) / kSampleRate;
            const double windowEndSec = std::min(totalSeconds, windowStartSec + 30.0);
            const QString windowStatus =
                QStringLiteral("Transcribing %1–%2 of %3…")
                    .arg(formatClock(windowStartSec), formatClock(windowEndSec),
                         formatClock(totalSeconds));
            if (!report(static_cast<double>(cursor) / total, windowStatus)) {
                result.cancelled = true;
                return result;
            }

            const std::vector<float> mel = d->logMel(pcm.data() + cursor, total - cursor);

            Ort::Value encHidden = d->runEncoder(mel);

            // Language detection on the first window only (skipped when a language is forced).
            if (!forceLanguage && cursor == 0) {
                if (!report(0.0, QStringLiteral("Detecting language…"))) {
                    result.cancelled = true;
                    return result;
                }
                std::vector<int64_t> ids{d->sotToken};
                const int64_t idShape[2] = {1, 1};
                Ort::Value idTensor =
                    Ort::Value::CreateTensor<int64_t>(ort::cpuMemory(), ids.data(), ids.size(), idShape, 2);
                Ort::Value encView = floatView(encHidden, ort::cpuMemory());
                std::vector<Ort::Value> ins;
                ins.push_back(std::move(idTensor));
                ins.push_back(std::move(encView));
                std::vector<const char *> inN{d->decInNames[0].c_str(), d->decInNames[1].c_str()};
                std::vector<const char *> outN;
                for (const auto &n : d->decOutNames)
                    outN.push_back(n.c_str());
                auto outs = d->decoder->Run(Ort::RunOptions{nullptr}, inN.data(), ins.data(), ins.size(),
                                            outN.data(), outN.size());
                const float *logits = outs[0].GetTensorMutableData<float>();
                float best = -1e30f;
                for (const int lang : d->languageTokenIds) {
                    if (lang >= 0 && lang < d->vocab && logits[lang] > best) {
                        best = logits[lang];
                        languageToken = lang;
                    }
                }
                if (!report(0.0, windowStatus)) {
                    result.cancelled = true;
                    return result;
                }
            }

            // Prompt: <|sot|> <lang> <|transcribe|>  (timestamps enabled).
            std::vector<int64_t> prompt{d->sotToken, languageToken, d->transcribeToken};

            const double windowFrac = static_cast<double>(cursor) / total;
            const std::vector<int> generated = d->decodeWindow(
                encHidden, prompt, [&](const QString &msg) { report(windowFrac, msg); });

            // --- segment the generated tokens by timestamp pairs ---
            double lastSegmentEnd = -1.0;
            double segStart = -1.0;
            std::vector<int> textTokens;
            auto flush = [&](double end) {
                if (segStart >= 0.0 && !textTokens.empty()) {
                    const QString text = d->tokenizer.decode(textTokens).trimmed();
                    const double absStart = windowStartSec + segStart;
                    const double absEnd = windowStartSec + end;
                    if (!text.isEmpty() && !isDegenerateTranscript(text) && absStart < totalSeconds) {
                        SubtitleCue cue;
                        cue.startUs = secondsToUs(absStart);
                        cue.endUs = secondsToUs(std::min(absEnd, totalSeconds));
                        cue.text = text;
                        if (cue.endUs > cue.startUs)
                            result.cues.append(cue);
                    }
                }
                textTokens.clear();
            };

            for (const int tok : generated) {
                if (tok >= d->timestampBegin) {
                    const double t = (tok - d->timestampBegin) * 0.02;
                    if (segStart < 0.0) {
                        segStart = t;
                    } else {
                        flush(t);
                        lastSegmentEnd = t;
                        segStart = t;
                    }
                } else if (tok != d->eosToken) {
                    textTokens.push_back(tok);
                }
            }
            // Do not flush trailing text without a closing timestamp. That path was promoting
            // greedy collapse loops (e.g. "අපි අපි අපි…") into cues; openai-whisper only keeps
            // properly closed <|start|> text <|end|> pairs.

            qWarning() << "[whisper] window" << windowStartSec << "tokens" << generated.size()
                       << "cues so far" << result.cues.size()
                       << "langToken" << languageToken;

            double advance = (lastSegmentEnd > 0.05) ? lastSegmentEnd : 30.0;
            advance = std::min(advance, 30.0);
            if (advance < 0.05)
                advance = 30.0;
            // If the window produced nothing usable, still advance so we don't stall.
            if (generated.empty() || lastSegmentEnd < 0.05)
                advance = std::min(30.0, std::max(1.0, totalSeconds - windowStartSec));
            cursor += static_cast<int>(std::llround(advance * kSampleRate));
        }
    } catch (const Ort::Exception &e) {
        result.cues.clear();
        result.error = QStringLiteral("Speech recognition failed: ") + QString::fromUtf8(e.what());
        qWarning() << "[whisper]" << result.error;
        return result;
    }

    if (progress)
        progress(1.0, QStringLiteral("Finishing up…"));
    sortSubtitleCues(result.cues);
    result.language = d->languageByCode.key(languageToken);
    result.ok = true;
    return result;
}

} // namespace drift
