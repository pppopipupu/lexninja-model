using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using HarmonyLib;
using LexNinja2.LexNinja2Code;
using LexNinja2.LexNinja2Code.Api;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Modding;
using STS2RitsuLib;
using STS2RitsuLib.Cards.FreePlay;
using STS2RitsuLib.Content;
using STS2RitsuLib.Interop;
using STS2RitsuLib.Patching.Core;

namespace LexTraining;

public static class NinjaBootstrap
{
    private static readonly Assembly Rules = typeof(MainFile).Assembly;

    public static void AddTranslations(string table, Dictionary<string,string> strings)
    {
        using var stream = Rules.GetManifestResourceStream($"lex.{table}.json");
        if (stream == null) return;
        foreach (var pair in JsonSerializer.Deserialize<Dictionary<string,string>>(stream)!)
            strings.Add(pair.Key, pair.Value);
    }

    // The frozen RitsuLib build exposes its rule patches as internal IPatchMethod implementations.
    // Restrict activation to these names. Never run its general UI, updater or telemetry bootstrap.
    private static void InstallPatches()
    {
        var patcher = RitsuLibFramework.CreatePatcher(MainFile.ModId, "headless");
        string[] names = {
            "ArchaicToothGetTranscendenceStarterCardPatch", "ArchaicToothGetTranscendenceTransformedCardPatch",
            "ArchaicToothTranscendenceCardsPatch", "DustyTomeSetupForPlayerPatch", "TouchOfOrobasGetUpgradedStarterRelicPatch",
            "CardKeywordGetTitleModRoutePatch", "CardKeywordGetDescriptionModRoutePatch", "CardKeywordGetCardTextModRoutePatch",
            "HoverTipFactoryFromKeywordPatch", "CardModelHoverTipsModKeywordPatch",
            "AncientDialoguePopulateLocKeysPatch", "ModelCloneRegistryPatch", "CharacterUnlockEpochRuntimeCompatibilityPatch",
            "EliteEpochCompatibilityPatch", "BossEpochCompatibilityPatch", "AscensionOneEpochCompatibilityPatch",
            "PostRunCharacterUnlockEpochCompatibilityPatch",
            "AllCharactersPatch", "AllPowersPatch", "AllSharedEventsPatch", "AllEventsPatch",
            "AllRelicPoolsPatch", "AllRelicsPatch", "AllPotionPoolsPatch",
            "ModelDbModdedEntryPatch", "ModelDbModdedIdPatch", "ModelDbIdentityCallSitePatch",
            "DynamicActContentPatchBootstrap", "DynamicCharacterStarterContentPatchBootstrap",
            "HookedSingletonCreatePatch", "HookedSingletonCombatResetPatch", "HookedSingletonReleasePatch",
            "RunStateHookListenersPatch", "CombatStateHookListenersPatch", "HookPlayerChoiceContextConstructorPatch",
            "CombatHistoryClearSecondaryResourcesPatch", "CardModelCanPlaySecondaryResourcesPatch",
            "CardModelSpendResourcesSecondaryResourcesPatch", "CardCmdAutoPlaySecondaryResourceXCapturePatch",
            "CardModelOnPlayWrapperSecondaryResourcesPatch", "HookBeforeCardPlayedSecondaryResourcesPatch",
            "CardModelEndOfTurnSecondaryResourcesPatch", "HookAfterSideTurnStartSecondaryResourcesPatch"
        };
        var types = typeof(RitsuLibFramework).Assembly.GetTypes();
        var register = typeof(ModPatcherExtensions).GetMethod("RegisterPatch")!;
        foreach (string name in names)
        {
            var patch = types.SingleOrDefault(t => t.Name == name) ?? throw new TypeLoadException(name);
            register.MakeGenericMethod(patch).Invoke(null, new object[] { patcher });
        }
        var bind = AccessTools.Method(typeof(RitsuLibFramework), "RegisterFrameworkPatcher");
        var area = Enum.Parse(bind.GetParameters()[0].ParameterType, "ContentRegistry");
        bind.Invoke(null, new object[] { area, patcher });
        if (!patcher.PatchAll()) throw new InvalidOperationException("RitsuLib headless patches failed");
    }

    public static void Register()
    {
        var mods = (List<Mod>)AccessTools.Field(typeof(ModManager), "_mods").GetValue(null)!;
        if (mods.Count != 0) throw new InvalidOperationException("Expected isolated mod list");
        mods.Add(new Mod {
            path = Rules.Location, state = ModLoadState.Loaded,
            manifest = new ModManifest { id = MainFile.ModId, name = MainFile.ModId, version = "3.1.4", hasDll = true }
        });
        ModManager.AssociateAssemblyWithMod(MainFile.ModId, Rules);
        InstallPatches();
        ModTypeDiscoveryHub.RegisterModAssembly(MainFile.ModId, Rules);
        var localization = typeof(RitsuLibFramework).Assembly.GetType(
            "STS2RitsuLib.Combat.SecondaryResources.SecondaryResourceLocalizationBootstrap", true)!;
        AccessTools.Method(localization, "Initialize").Invoke(null, null);
        var bridge = typeof(RitsuLibFramework).Assembly.GetType(
            "STS2RitsuLib.Combat.SecondaryResources.SecondaryResourceCloneBridge", throwOnError: true)!;
        AccessTools.Method(bridge, "Initialize").Invoke(null, null);
        var freePlay = typeof(RitsuLibFramework).Assembly.GetType(
            "STS2RitsuLib.Cards.FreePlay.FreePlayBindingRegistry", throwOnError: true)!;
        AccessTools.Method(freePlay, "Initialize").Invoke(null, null);
        LexKela.Register();
        NinjaRunData.Initialize();
        var harmony = new Harmony("LexTraining");
        InstallHeadlessFreePlayPatches(harmony);
        AccessTools.Method(typeof(ModTypeDiscoveryHub), "EnsureBuiltInContributorsRegistered").Invoke(null, null);
        AccessTools.Method(typeof(ModTypeDiscoveryHub), "RunOnce").Invoke(null, new object[] { harmony });
        var formatters = typeof(RitsuLibFramework).Assembly.GetType(
            "STS2RitsuLib.Localization.Patches.LocManagerLoadLocFormattersPostfixPatch", true)!;
        var manager = MegaCrit.Sts2.Core.Localization.LocManager.Instance!;
        var formatter = AccessTools.Field(manager.GetType(), "_smartFormatter").GetValue(manager);
        AccessTools.Method(formatters, "Postfix").Invoke(null, new object?[] { formatter });
        AccessTools.Method(typeof(ModContentRegistry), "FreezeRegistrations").Invoke(null, new object[] { "ModelDb.Init" });

        // TestMode skips Workshop discovery. Both model initialization and serialization need the same list.
        var extra = Rules.GetTypes().Where(t => !t.IsAbstract && typeof(AbstractModel).IsAssignableFrom(t))
            .OrderBy(t => t.FullName, StringComparer.Ordinal).ToArray();
        var all = ModelDb.AllAbstractModelSubtypes.Union(extra).ToArray();
        AccessTools.Field(typeof(ModelDb), "_allAbstractModelSubtypes").SetValue(null, all);
    }

    private static void InstallHeadlessFreePlayPatches(Harmony harmony)
    {
        // Equivalent to RitsuLib's FreePlayBindingPatches without Godot UI refresh and without
        // populating ConditionalWeakTable / wrapping async Tasks for cards never marked free.
        harmony.Patch(
            AccessTools.Method(typeof(CardModel), nameof(CardModel.SetToFreeThisTurn)),
            postfix: new HarmonyMethod(typeof(NinjaBootstrap), nameof(OnSetToFreeThisTurn)));
        harmony.Patch(
            AccessTools.Method(typeof(CardModel), nameof(CardModel.SetToFreeThisCombat)),
            postfix: new HarmonyMethod(typeof(NinjaBootstrap), nameof(OnSetToFreeThisCombat)));
        harmony.Patch(
            AccessTools.Method(typeof(CardModel), nameof(CardModel.EndOfTurnCleanup)),
            postfix: new HarmonyMethod(typeof(NinjaBootstrap), nameof(OnEndOfTurnCleanup)));
        harmony.Patch(
            AccessTools.Method(
                typeof(CardModel),
                nameof(CardModel.OnPlayWrapper),
                new[] { typeof(PlayerChoiceContext), typeof(Creature), typeof(bool), typeof(ResourceInfo), typeof(bool) }),
            postfix: new HarmonyMethod(typeof(NinjaBootstrap), nameof(OnPlayWrapperPostfix)));
    }

    private static void OnSetToFreeThisTurn(CardModel __instance) =>
        FreePlayBindingRegistry.MarkCardFreeThisTurn(__instance);

    private static void OnSetToFreeThisCombat(CardModel __instance) =>
        FreePlayBindingRegistry.MarkCardFreeThisCombat(__instance);

    private static void OnEndOfTurnCleanup(CardModel __instance)
    {
        if (FreePlayBindingRegistry.IsCardFreeForUpcomingPlay(__instance))
            FreePlayBindingRegistry.ClearCardFreeThisTurn(__instance);
    }

    private static void OnPlayWrapperPostfix(CardModel __instance, ref Task __result)
    {
        if (__result.IsCompleted)
        {
            if (FreePlayBindingRegistry.IsCardFreeForUpcomingPlay(__instance))
                FreePlayBindingRegistry.ClearCardFreeAfterPlayed(__instance);
            return;
        }
        if (FreePlayBindingRegistry.IsCardFreeForUpcomingPlay(__instance))
            __result = ClearFreeAfterPlayAsync(__instance, __result);
    }

    private static async Task ClearFreeAfterPlayAsync(CardModel card, Task original)
    {
        try
        {
            await original;
        }
        finally
        {
            FreePlayBindingRegistry.ClearCardFreeAfterPlayed(card);
        }
    }

    public static (int Amount, int Spent) CombatResource(MegaCrit.Sts2.Core.Entities.Players.Player player)
    {
        if (player.Character is not LexNinja2.LexNinja2Code.Character.LexNinja2) return default;
        var state = (MegaCrit.Sts2.Core.Runs.RunState)player.RunState;
        var tracker = state.RunModels.OfType<LexNinja2.LexNinja2Code.Singleton.LexKelaSingleton>().Single();
        return (LexKela.Get(player), tracker.SpentThisTurn(player) ? 1 : 0);
    }

    public static void Validate()
    {
        var character = ModelDb.AllCharacters.Single(c => c.Id.Entry == "LEX_NINJA2_CHARACTER_LEX_NINJA2");
        var cards = character.StartingDeck.ToArray();
        var relic = character.StartingRelics.Single();
        if (cards.Length != 10 || relic.Id.Entry != "LEX_NINJA2_RELIC_LOTUS_BOX")
            throw new InvalidOperationException("Incorrect LexNinja starting content");
    }
}
