using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using BaseLib.Utils;
using LexNinja2.LexNinja2Code.Api;
using LexNinja2.LexNinja2Code.Api.Cards;
using LexNinja2.LexNinja2Code.Api.DynamicVars;
using LexNinja2.LexNinja2Code.Api.Extensions;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Powers;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.HoverTips;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Nodes.Rooms;

using MegaCrit.Sts2.Core.ValueProps;

namespace LexNinja2.LexNinja2Code.Cards.Rares;

public class TakeYourHeart()
    : LexNinja2NinjutsuCard(2, CardType.Attack, CardRarity.Rare, TargetType.AnyEnemy)
{
    private const string DebuffAmount = "DebuffAmount";

    protected override IEnumerable<DynamicVar> CanonicalVars =>
        [new NinjutsuVar(10), new DamageVar(10, ValueProp.Move), new(DebuffAmount, 2)];
    protected override IEnumerable<IHoverTip> AdditionalHoverTips =>
        [HoverTipFactory.FromPower<ArtifactPower>()];
    public override IEnumerable<CardKeyword> CanonicalKeywords =>
        [CardKeyword.Exhaust, NinjaKeyword.Hand];
    public override CardMultiplayerConstraint MultiplayerConstraint =>
        CardMultiplayerConstraint.SingleplayerOnly;

    protected override async Task OnPlay(PlayerChoiceContext choiceContext, CardPlay play)
    {
        if (!IsEnoughDebuff(play.Target!) || !Ninjutsu(play))
        {
            await CommonActions
                .CardAttack(this, play)
                .Execute(choiceContext);
            return;
        }

        await CommonActions
            .CardAttack(this, play)
            .Execute(choiceContext);
        await CreatureCmd.Kill(play.Target!, true);
    }

    protected override void OnUpgrade()
    {
        EnergyCost.UpgradeBy(-1);
    }

    public override string CustomPortraitPath => $"TakeYourHeart_p.png".BigCardImagePath();
    public override string PortraitPath => $"TakeYourHeart.png".CardImagePath();
    public override string BetaPortraitPath => $"beta/TakeYourHeart.png".CardImagePath();

    private bool IsEnoughDebuff(Creature target)
    {
        var debuffAmount = target
            .Powers.Where(p => p.TypeForCurrentAmount == PowerType.Debuff)
            .Sum(p => Math.Abs(p.Amount));
        return debuffAmount >= DynamicVars[DebuffAmount].IntValue;
    }

    protected override bool ShouldGlowGoldInternal =>
        base.ShouldGlowGoldInternal
        && CombatState != null
        && CombatState.HittableEnemies.Any(IsEnoughDebuff);
}
