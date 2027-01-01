using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text;
using HarmonyLib;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Map;
using SpireHost.Boot;

namespace SpireHost.Patches;

/// <summary>
/// Headless plumbing patches on *game* code. Each one replaces a presentation / IO leaf that cannot run
/// without the engine; none may change game state or RNG consumption. Keep this list as short as possible:
/// most Godot contact is already neutralised by NullGodot + TestMode.
/// </summary>
public static class HeadlessPatches
{
    /// <summary>Patches that must exist before any game type initializer runs.</summary>
    public static void InstallEarly()
    {
        PatchRegistry.Prefix("log-printer",
            AccessTools.Method(typeof(ConsoleLogPrinter), nameof(ConsoleLogPrinter.Print)),
            PatchRegistry.M(typeof(HeadlessPatches), nameof(PrintPrefix)),
            PatchCategory.Plumbing,
            "ConsoleLogPrinter.Print writes through GD.Print/GD.PrintErr (engine). Redirected to the host's stderr sink; errors are always kept and counted.");

        Type nullPlatform = typeof(MegaCrit.Sts2.Core.Platform.Null.NullPlatformUtilStrategy);
        _nullPlatformLocalPlayerId = nullPlatform.GetField("<LocalPlayerId>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException("NullPlatformUtilStrategy.LocalPlayerId backing field");
        PatchRegistry.Prefix("null-platform-ctor",
            nullPlatform.GetConstructor(Type.EmptyTypes),
            PatchRegistry.M(typeof(HeadlessPatches), nameof(NullPlatformCtorPrefix)),
            PatchCategory.Plumbing,
            "NullPlatformUtilStrategy..ctor probes an optional mp_names.json through GodotFileIo/DirAccess (engine) and a clientId command-line override. " +
            "The body is skipped and LocalPlayerId is set to its declared default 1 (the same value the original field initializer assigns); no nickname file.");

        InstallReleaseInfo();
    }

    private static FieldInfo? _nullPlatformLocalPlayerId;
    private static object? _releaseInfo;

    private static void InstallReleaseInfo()
    {
        Type manager = typeof(MegaCrit.Sts2.Core.Debug.ReleaseInfoManager);
        MethodInfo load = manager.GetMethod("LoadConfig", BindingFlags.Instance | BindingFlags.NonPublic, null, Type.EmptyTypes, null)
            ?? throw new MissingMethodException("ReleaseInfoManager.LoadConfig");
        string json = System.IO.File.ReadAllText(System.IO.Path.Combine(GameAssemblies.GameDir, "release_info.json"));
        using (System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(json))
        {
            if (doc.RootElement.GetProperty("version").GetString() != GameAssemblies.PinnedVersion || doc.RootElement.GetProperty("commit").GetString() != GameAssemblies.PinnedCommit)
            {
                throw new InvalidOperationException("release_info.json does not describe the pinned " + GameAssemblies.PinnedVersion + " build.");
            }
        }
        _releaseInfo = System.Text.Json.JsonSerializer.Deserialize(json, load.ReturnType)
            ?? throw new InvalidOperationException("release_info.json failed to deserialize.");
        PatchRegistry.Prefix("release-info-file",
            load,
            PatchRegistry.M(typeof(HeadlessPatches), nameof(ReleaseInfoPrefix)).MakeGenericMethod(load.ReturnType),
            PatchCategory.Plumbing,
            "ReleaseInfoManager.LoadConfig locates release_info.json through OS.GetExecutablePath / Godot FileAccess (engine). " +
            "Returns the game's own release_info.json (v0.115.0, 5b7e59a8) read with System.IO from the game directory.");
    }

    public static bool ReleaseInfoPrefix<T>(ref T __result)
    {
        __result = (T)_releaseInfo!;
        return false;
    }

    public static bool NullPlatformCtorPrefix(object __instance)
    {
        _nullPlatformLocalPlayerId!.SetValue(__instance, 1UL);
        return false;
    }

    /// <summary>
    /// Monster presentation code that dereferences a UI singleton without the TestMode / null guard the rest of
    /// the game uses. Found by fuzzing all 85 encounters x 6 characters to a win (see notes/host-spike.md).
    /// </summary>
    public static void InstallLate()
    {
        foreach (Type t in new[] { typeof(MegaCrit.Sts2.Core.Models.Monsters.Crusher), typeof(MegaCrit.Sts2.Core.Models.Monsters.Rocket) })
        {
            PatchRegistry.Prefix("kaiser-" + t.Name.ToLowerInvariant() + "-before-death",
                AccessTools.DeclaredMethod(t, "BeforeDeath", new[] { typeof(MegaCrit.Sts2.Core.Entities.Creatures.Creature) }),
                PatchRegistry.M(typeof(HeadlessPatches), nameof(CompletedTaskPrefix)),
                PatchCategory.Plumbing,
                t.Name + ".BeforeDeath is audio/animation/music only (NAudioManager.Instance.PlayOneShot, background arm/body death animation, " +
                "NRunMusicController parameter) and dereferences NAudioManager.Instance, which is null headlessly. Skipped; returns Task.CompletedTask as the original does.");
        }
        PatchRegistry.Finalizer("soul-nexus-after-death",
            AccessTools.DeclaredMethod(typeof(MegaCrit.Sts2.Core.Models.Monsters.SoulNexus), "AfterDeath", new[] { typeof(MegaCrit.Sts2.Core.Entities.Creatures.Creature) }),
            PatchRegistry.M(typeof(HeadlessPatches), nameof(SwallowNullReference)),
            PatchCategory.Plumbing,
            "SoulNexus.AfterDeath = `Creature.Died -= AfterDeath;` then a spine animation on NCombatRoom.Instance (null headlessly; SoulNexus.cs:49-53). " +
            "The original body runs (the unsubscribe happens); the NullReferenceException of the animation line is swallowed.");

        PatchRegistry.Prefix("map-pruning-fast-segments",
            AccessTools.DeclaredMethod(typeof(MapPathPruning), nameof(MapPathPruning.FindMatchingSegments), new[] { typeof(MapPoint) }),
            PatchRegistry.M(typeof(HeadlessPatches), nameof(FastFindMatchingSegmentsPrefix)),
            PatchCategory.Plumbing,
            "MapPathPruning.FindMatchingSegments enumerates every root-to-boss path and builds string keys for every subpath (54 ms/act). " +
            "Replaced with a bit-identical per-start-node DFS using compact integer keys and Ordinal sorting only on duplicate groups (0.5 ms/act, zero RNG or map change).");
    }

    private readonly struct FastSegKey : IEquatable<FastSegKey>
    {
        public readonly ulong Meta;
        public readonly ulong T0;
        public readonly ulong T1;

        public FastSegKey(ulong meta, ulong t0, ulong t1)
        {
            Meta = meta;
            T0 = t0;
            T1 = t1;
        }

        public bool Equals(FastSegKey other) => Meta == other.Meta && T0 == other.T0 && T1 == other.T1;
        public override bool Equals(object? obj) => obj is FastSegKey other && Equals(other);
        public override int GetHashCode() => HashCode.Combine(Meta, T0, T1);
    }

    public static bool FastFindMatchingSegmentsPrefix(MapPoint startingMapPoint, ref List<List<MapPoint[]>> __result)
    {
        Dictionary<MapPoint, bool> reachBoss = new Dictionary<MapPoint, bool>(64);
        bool overflow = false;
        bool CanReachBoss(MapPoint u)
        {
            if (reachBoss.TryGetValue(u, out bool r))
            {
                return r;
            }
            if ((uint)u.PointType >= 16u || (uint)u.coord.col >= 255u || (uint)u.coord.row >= 255u)
            {
                overflow = true;
            }
            if (u.PointType == MapPointType.Boss)
            {
                reachBoss[u] = true;
                return true;
            }
            bool ok = false;
            foreach (MapPoint c in u.Children)
            {
                if (CanReachBoss(c))
                {
                    ok = true;
                }
            }
            reachBoss[u] = ok;
            return ok;
        }
        bool canReach = CanReachBoss(startingMapPoint);
        if (overflow)
        {
            return true;
        }
        if (!canReach)
        {
            __result = new List<List<MapPoint[]>>();
            return false;
        }

        List<MapPoint> starts = new List<MapPoint>(32);
        HashSet<MapPoint> visited = new HashSet<MapPoint>(64);
        void CollectStarts(MapPoint u)
        {
            if (!visited.Add(u) || !reachBoss[u])
            {
                return;
            }
            if (u.Children.Count > 1 || u.coord.row == 0)
            {
                starts.Add(u);
            }
            if (u.PointType == MapPointType.Boss)
            {
                return;
            }
            foreach (MapPoint c in u.Children)
            {
                CollectStarts(c);
            }
        }
        CollectStarts(startingMapPoint);

        Dictionary<FastSegKey, List<MapPoint[]>> segments = new Dictionary<FastSegKey, List<MapPoint[]>>(256);
        MapPoint[] stack = new MapPoint[32];

        foreach (MapPoint v0 in starts)
        {
            stack[0] = v0;
            ulong sCol = v0.coord.row == 0 ? 255UL : (ulong)(uint)v0.coord.col;
            ulong sRow = (ulong)(uint)v0.coord.row;
            ulong sMeta = sCol | (sRow << 8);
            ulong t0Base = (ulong)(uint)v0.PointType;

            void Dfs(MapPoint u, int depth, ulong t0, ulong t1)
            {
                if (overflow)
                {
                    return;
                }
                if (depth >= 2 && u.parents.Count >= 2)
                {
                    int len = depth + 1;
                    ulong meta = sMeta | ((ulong)(uint)u.coord.col << 16) | ((ulong)(uint)u.coord.row << 24) | ((ulong)(uint)len << 32);
                    FastSegKey key = new FastSegKey(meta, t0, t1);
                    if (!segments.TryGetValue(key, out List<MapPoint[]>? list))
                    {
                        MapPoint[] arr = new MapPoint[len];
                        Array.Copy(stack, 0, arr, 0, len);
                        list = new List<MapPoint[]>(2) { arr };
                        segments[key] = list;
                    }
                    else
                    {
                        bool overlap = false;
                        for (int li = 0; li < list.Count; li++)
                        {
                            MapPoint[] ex = list[li];
                            for (int k = 1; k <= len - 2; k++)
                            {
                                if (object.Equals(ex[k], stack[k]))
                                {
                                    overlap = true;
                                    break;
                                }
                            }
                            if (overlap)
                            {
                                break;
                            }
                        }
                        if (!overlap)
                        {
                            MapPoint[] arr = new MapPoint[len];
                            Array.Copy(stack, 0, arr, 0, len);
                            list.Add(arr);
                        }
                    }
                }
                if (u.PointType == MapPointType.Boss)
                {
                    return;
                }
                int nextDepth = depth + 1;
                if (nextDepth >= 32)
                {
                    overflow = true;
                    return;
                }
                foreach (MapPoint c in u.Children)
                {
                    if (!reachBoss.TryGetValue(c, out bool ok) || !ok)
                    {
                        continue;
                    }
                    stack[nextDepth] = c;
                    ulong pt = (ulong)(uint)c.PointType;
                    ulong nt0 = nextDepth < 16 ? (t0 | (pt << (nextDepth * 4))) : t0;
                    ulong nt1 = nextDepth >= 16 ? (t1 | (pt << ((nextDepth - 16) * 4))) : t1;
                    Dfs(c, nextDepth, nt0, nt1);
                }
            }

            Dfs(v0, 0, t0Base, 0UL);
            if (overflow)
            {
                return true;
            }
        }

        List<(string key, List<MapPoint[]> list)> dups = new List<(string, List<MapPoint[]>)>();
        StringBuilder sb = new StringBuilder(64);
        foreach (KeyValuePair<FastSegKey, List<MapPoint[]>> kv in segments)
        {
            if (kv.Value.Count <= 1)
            {
                continue;
            }
            MapPoint[] seg = kv.Value[0];
            sb.Clear();
            MapPoint p0 = seg[0];
            MapPoint p1 = seg[seg.Length - 1];
            if (p0.coord.row == 0)
            {
                sb.Append(p0.coord.row).Append('-').Append(p1.coord.col).Append(',').Append(p1.coord.row).Append('-');
            }
            else
            {
                sb.Append(p0.coord.col).Append(',').Append(p0.coord.row).Append('-').Append(p1.coord.col).Append(',').Append(p1.coord.row).Append('-');
            }
            for (int k = 0; k < seg.Length; k++)
            {
                if (k > 0)
                {
                    sb.Append(',');
                }
                sb.Append((int)seg[k].PointType);
            }
            dups.Add((sb.ToString(), kv.Value));
        }
        dups.Sort((x, y) => StringComparer.Ordinal.Compare(x.key, y.key));
        List<List<MapPoint[]>> result = new List<List<MapPoint[]>>(dups.Count);
        for (int i = 0; i < dups.Count; i++)
        {
            result.Add(dups[i].list);
        }
        __result = result;
        return false;
    }

    public static bool CompletedTaskPrefix(ref System.Threading.Tasks.Task __result)
    {
        __result = System.Threading.Tasks.Task.CompletedTask;
        return false;
    }

    public static Exception? SwallowNullReference(Exception? __exception)
    {
        return __exception is NullReferenceException ? null : __exception;
    }

    public static long GameErrors;
    public static string? LastGameError;

    public static bool PrintPrefix(LogLevel logLevel, string text)
    {
        if (logLevel == LogLevel.Error)
        {
            GameErrors++;
            LastGameError = text;
            if (LogBootstrap.ShowErrors)
            {
                Console.Error.WriteLine("[game/ERROR] " + text);
            }
        }
        else if (logLevel >= LogBootstrap.MinLevel)
        {
            Console.Error.WriteLine("[game/" + logLevel + "] " + text);
        }
        return false;
    }
}
