using System.Threading.Tasks;
using Godot;
using LexNinja2.LexNinja2Code.Api.Extensions;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.HoverTips;
using MegaCrit.Sts2.Core.Models;
using STS2RitsuLib;
using STS2RitsuLib.Combat.SecondaryResources;

namespace LexNinja2.LexNinja2Code.Api;

public class LexKela
{
    public static SecondaryResourceDefinition Definition { get; private set; } = null!;
    public static string Id { get; private set; } = string.Empty;

    public static void Register()
    {
        var resources = RitsuLibFramework.GetSecondaryResourceRegistry(MainFile.ModId);

        Definition = resources.Register(
            "lex_kela",
            new SecondaryResourceDefinition(
                defaultAmount: 0,
                baseMaxAmount: null,
                turnStartPolicy: SecondaryResourceTurnStartPolicy.None,
                persistencePolicy: SecondaryResourcePersistencePolicy.Combat,
                smallIconPath: "res://LexNinja2/images/secondary_resource/LexKela.png",
                largeIconPath: "LexKela.png".BigPowerImagePath()
            )
        );

        Id = Definition.Id;
    }

    public static int Get(Player player)
    {
        return SecondaryResourceCmd.Get(player, Id);
    }

    public static async Task Gain(Player player, int amount, AbstractModel? source = null)
    {
        await SecondaryResourceCmd.Gain(player, Id, amount, source);
    }

    public static async Task Gain(CardModel card, int amount)
    {
        await Gain(card.Owner, amount, card);
    }

    public static async Task Gain(CardModel card)
    {
        await Gain(card, card.DynamicVars.LexKela().IntValue);
    }

    public static async Task Lose(Player player, int amount, AbstractModel? source = null)
    {
        await SecondaryResourceCmd.Lose(player, Id, amount, source);
    }

    public static async Task Set(Player player, int amount, AbstractModel? source = null)
    {
        await SecondaryResourceCmd.Set(player, Id, amount, source);
    }

    public static async Task<bool> Spend(
        Player player,
        int amount,
        CardModel? card = null,
        AbstractModel? source = null
    )
    {
        return await SecondaryResourceCmd.Spend(player, Id, amount, card, source);
    }

    public static async Task<bool> Spend(CardModel card)
    {
        return await Spend(card.Owner, card.DynamicVars.Ninjutsu().IntValue, card, card);
    }

    public static async Task Reset(Player player, AbstractModel? source = null)
    {
        await SecondaryResourceCmd.Reset(player, Id, source: source);
    }

    public static async Task Reset(CardModel card)
    {
        await Reset(card.Owner, card);
    }

    public static IHoverTip HoverTip()
    {
        return SecondaryResourceHoverTipFactory.Create(Definition, 0);
    }
}
