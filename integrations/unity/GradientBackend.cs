// integrations/unity/GradientBackend.cs
// GRADIENT as a backend for Unity (6000.0+): an editor window that renders a seamless texture on a
// running GRADIENT server and makes its PBR maps there (pbr_net m, Marigold or classical), and a
// Project-window action that sends selected textures for maps. The map files keep the Texture Map
// Generator's names (<texture>_normal.png, _height, _ao, _albedo, _roughness, _metallic, packs and
// _maps.json), so they sit next to the texture like the package's own output.
//
// Put this file in an Editor folder (or next to com.local.texturemapgen's Editor scripts) and open
// Window > GRADIENT Backend. GRADIENT must be running (gradient serve, default http://127.0.0.1:8000).
// It talks plain HTTP + JSON; nothing else is needed.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using UnityEditor;
using UnityEngine;
using UnityEngine.Networking;

namespace TextureMapGen.Gradient
{
    [Serializable] class ImageResult { public string image_base64; public long seed; }
    [Serializable] class RenderResponse { public ImageResult[] images; }
    [Serializable] class MapFile { public string kind; public string file; public bool color; }
    [Serializable] class MapSet { public string set_id; public string name; public string method; public string model; public MapFile[] maps; public string sidecar; public string[] notes; }
    [Serializable] class ErrorBody { public string detail; }

    public static class GradientClient
    {
        public static string Url
        {
            get => EditorPrefs.GetString("GRADIENT.url", "http://127.0.0.1:8000");
            set => EditorPrefs.SetString("GRADIENT.url", value.TrimEnd('/'));
        }

        static async Task<byte[]> Send(string method, string path, string json, int timeoutSeconds)
        {
            using var req = new UnityWebRequest(Url + "/api/v1" + path, method);
            if (json != null)
            {
                req.uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(json));
                req.SetRequestHeader("Content-Type", "application/json");
            }
            req.downloadHandler = new DownloadHandlerBuffer();
            req.timeout = timeoutSeconds;
            var op = req.SendWebRequest();
            while (!op.isDone) await Task.Yield();
            if (req.result != UnityWebRequest.Result.Success)
            {
                string detail = req.error;
                try
                {
                    var body = JsonUtility.FromJson<ErrorBody>(req.downloadHandler.text);
                    if (!string.IsNullOrEmpty(body?.detail)) detail = body.detail;
                }
                catch (ArgumentException) { }
                throw new Exception($"GRADIENT {method} {path}: {detail}");
            }
            return req.downloadHandler.data;
        }

        static string Q(string s)
        {
            var sb = new StringBuilder("\"");
            foreach (char c in s ?? "")
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 32) sb.AppendFormat("\\u{0:x4}", (int)c); else sb.Append(c);
                        break;
                }
            }
            return sb.Append('"').ToString();
        }

        /// <summary>The installed diffusion models (names for model_id).</summary>
        public static async Task<string[]> Models()
        {
            string text = Encoding.UTF8.GetString(await Send("GET", "/system/models/diffusion", null, 30));
            // a JSON array of strings: wrap it so JsonUtility can read it
            var wrapped = JsonUtility.FromJson<StringList>("{\"items\":" + text + "}");
            return wrapped.items ?? Array.Empty<string>();
        }
        [Serializable] class StringList { public string[] items; }

        /// <summary>Text-to-image, queued on GRADIENT like any render (waits). tiling: none, x, y, xy.</summary>
        public static async Task<byte[]> Render(string model, string prompt, string negative, int width, int height,
            int steps, float cfg, long seed, string tiling)
        {
            string json = "{" +
                $"\"model_id\":{Q(model)},\"prompt\":{Q(prompt)},\"negative_prompt\":{Q(negative)}," +
                $"\"width\":{width},\"height\":{height},\"num_inference_steps\":{steps}," +
                $"\"guidance_scale\":{cfg.ToString(System.Globalization.CultureInfo.InvariantCulture)}," +
                (seed >= 0 ? $"\"seed\":{seed}," : "\"seed\":null,") +
                $"\"tiling\":{Q(tiling)}" + "}";
            var res = JsonUtility.FromJson<RenderResponse>(
                Encoding.UTF8.GetString(await Send("POST", "/generate/text-to-image", json, 3600)));
            if (res.images == null || res.images.Length == 0) throw new Exception("GRADIENT returned no image");
            return Convert.FromBase64String(res.images[0].image_base64);
        }

        /// <summary>A PBR map set of a PNG/JPG. method: hybrid (default), network, classical, marigold.
        /// seamless: auto (the image's tiling), none, x, y, xy.</summary>
        public static async Task<MapSet> Maps(byte[] image, string name, string method, string seamless)
        {
            string json = "{" +
                $"\"image_base64\":{Q(Convert.ToBase64String(image))},\"name\":{Q(name)}," +
                $"\"method\":{Q(method)},\"seamless\":{Q(seamless)}" + "}";
            return JsonUtility.FromJson<MapSet>(Encoding.UTF8.GetString(await Send("POST", "/pbr/maps", json, 1800)));
        }

        public static Task<byte[]> MapFileBytes(string setId, string file) =>
            Send("GET", $"/pbr/maps/{setId}/files/{UnityWebRequest.EscapeURL(file)}", null, 120);

        /// <summary>Writes the set's files next to the texture (Assets/...) and sets their import settings:
        /// the normal map as a normal map, data maps linear.</summary>
        public static async Task<List<string>> SaveMaps(MapSet set, string textureAssetPath)
        {
            string folder = Path.GetDirectoryName(textureAssetPath);
            var written = new List<string>();
            var files = new List<(string file, string kind, bool color)>();
            foreach (var m in set.maps) files.Add((m.file, m.kind, m.color));
            if (!string.IsNullOrEmpty(set.sidecar)) files.Add((set.sidecar, "sidecar", false));
            foreach (var (file, kind, color) in files)
            {
                string assetPath = Path.Combine(folder, file).Replace('\\', '/');
                File.WriteAllBytes(assetPath, await MapFileBytes(set.set_id, file));
                written.Add(assetPath);
                AssetDatabase.ImportAsset(assetPath);
                if (AssetImporter.GetAtPath(assetPath) is TextureImporter ti)
                {
                    if (kind == "normal") ti.textureType = TextureImporterType.NormalMap;
                    ti.sRGBTexture = color;
                    ti.SaveAndReimport();
                }
            }
            return written;
        }
    }

    public class GradientBackendWindow : EditorWindow
    {
        string url, prompt = "weathered stone wall with moss, seamless texture, even light";
        string negative = "text, watermark, frame";
        string folder = "Assets/Textures";
        string fileName = "gradient_texture";
        int modelIndex, width = 1024, height = 1024, steps = 28;
        float cfg = 6f;
        long seed = -1;
        int tilingIndex = 3, methodIndex;
        bool makeMaps = true;
        string[] models = Array.Empty<string>();
        string status = "";
        bool busy;
        static readonly string[] Tilings = { "none", "x", "y", "xy" };
        static readonly string[] Methods = { "hybrid", "network", "classical", "marigold" };

        [MenuItem("Window/GRADIENT Backend")]
        static void Open() => GetWindow<GradientBackendWindow>("GRADIENT");

        void OnEnable() => url = GradientClient.Url;

        // OnGUI stays synchronous: the work runs as a task and repaints the window when it ends
        void OnGUI()
        {
            EditorGUILayout.LabelField("Server", EditorStyles.boldLabel);
            using (new EditorGUILayout.HorizontalScope())
            {
                url = EditorGUILayout.TextField(url);
                if (GUILayout.Button("Connect", GUILayout.Width(80)) && !busy)
                {
                    GradientClient.Url = url;
                    _ = Run("Listing models…", async () => { models = await GradientClient.Models(); return $"{models.Length} models"; });
                }
            }
            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Texture", EditorStyles.boldLabel);
            modelIndex = EditorGUILayout.Popup("Model", Math.Min(modelIndex, Math.Max(0, models.Length - 1)), models);
            prompt = EditorGUILayout.TextField("Prompt", prompt);
            negative = EditorGUILayout.TextField("Negative", negative);
            width = EditorGUILayout.IntField("Width", width);
            height = EditorGUILayout.IntField("Height", height);
            steps = EditorGUILayout.IntSlider("Steps", steps, 1, 80);
            cfg = EditorGUILayout.Slider("CFG", cfg, 0f, 15f);
            seed = EditorGUILayout.LongField("Seed (-1 random)", seed);
            tilingIndex = EditorGUILayout.Popup("Seamless", tilingIndex, Tilings);
            folder = EditorGUILayout.TextField("Folder", folder);
            fileName = EditorGUILayout.TextField("File name", fileName);
            makeMaps = EditorGUILayout.Toggle("Make PBR maps", makeMaps);
            if (makeMaps) methodIndex = EditorGUILayout.Popup("Maps method", methodIndex, Methods);
            using (new EditorGUI.DisabledScope(busy || models.Length == 0))
            {
                if (GUILayout.Button("Render on GRADIENT"))
                    _ = Run("Rendering…", RenderAndSave);
            }
            if (!string.IsNullOrEmpty(status)) EditorGUILayout.HelpBox(status, MessageType.Info);
        }

        async Task<string> RenderAndSave()
        {
            byte[] png = await GradientClient.Render(models[modelIndex], prompt, negative, width, height, steps, cfg, seed, Tilings[tilingIndex]);
            Directory.CreateDirectory(folder);
            string path = $"{folder}/{fileName}.png";
            File.WriteAllBytes(path, png);
            AssetDatabase.ImportAsset(path);
            if (!makeMaps) return $"Saved {path}";
            status = "Making maps…";
            Repaint();
            var set = await GradientClient.Maps(png, fileName, Methods[methodIndex], "auto");
            var files = await GradientClient.SaveMaps(set, path);
            return $"Saved {path} and {files.Count} map files ({set.method}{(string.IsNullOrEmpty(set.model) ? "" : ", " + set.model)})";
        }

        async Task Run(string what, Func<Task<string>> work)
        {
            busy = true; status = what; Repaint();
            try { status = await work(); }
            catch (Exception e) { status = e.Message; Debug.LogException(e); }
            finally { busy = false; Repaint(); }
        }
    }

    static class GradientMenu
    {
        [MenuItem("Assets/Texture Maps/Generate Maps on GRADIENT", false, 1910)]
        static async void MapsForSelection()
        {
            foreach (var obj in Selection.objects)
            {
                if (obj is not Texture2D) continue;
                string path = AssetDatabase.GetAssetPath(obj);
                try
                {
                    var set = await GradientClient.Maps(File.ReadAllBytes(path), Path.GetFileNameWithoutExtension(path), "hybrid", "auto");
                    var files = await GradientClient.SaveMaps(set, path);
                    Debug.Log($"GRADIENT: {files.Count} map files for {path} ({set.method})");
                }
                catch (Exception e) { Debug.LogError($"GRADIENT maps for {path}: {e.Message}"); }
            }
        }

        [MenuItem("Assets/Texture Maps/Generate Maps on GRADIENT", true)]
        static bool CanMap() => Array.Exists(Selection.objects, o => o is Texture2D);
    }
}
