using System.Collections.Generic;
using System.Threading.Tasks;
using BaseLib.Utils;
using Godot;
using LexNinja2.LexNinja2Code.Api;
using LexNinja2.LexNinja2Code.Api.Cards;
using LexNinja2.LexNinja2Code.Api.DynamicVars;
using LexNinja2.LexNinja2Code.Api.Extensions;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.ValueProps;

namespace LexNinja2.LexNinja2Code.Cards.Rares;

public class GetPeopleTax()
    : LexNinja2NinjutsuCard(2, CardType.Attack, CardRarity.Rare, TargetType.AllEnemies)
{
    protected override IEnumerable<DynamicVar> CanonicalVars =>
        [
            new DamageVar(NinjaHelper.GetValueByChallengeMode(12, 15), ValueProp.Move),
            new GoldVar(12),
            new NinjutsuVar(NinjaHelper.GetValueByChallengeMode(3, 2)),
        ];
    public override IEnumerable<CardKeyword> CanonicalKeywords => [CardKeyword.Exhaust];
    public override bool CanBeGeneratedInCombat => false;

    protected override async Task OnPlay(PlayerChoiceContext choiceContext, CardPlay play)
    {
        if (Ninjutsu(play))
        {
            foreach (var enemy in CombatState!.HittableEnemies)
            {
                await PlayerCmd.GainGold(DynamicVars.Gold.IntValue, Owner);
            }
        }

        await CommonActions
            .CardAttack(this, play)
            .Execute(choiceContext);
    }

    protected override void OnUpgrade()
    {
        DynamicVars.Damage.UpgradeValueBy(NinjaHelper.GetValueByChallengeMode(4, 5));
        DynamicVars.Gold.UpgradeValueBy(3);
    }

    public override string CustomPortraitPath => $"GetPeopleTax_p.png".BigCardImagePath();
    public override string PortraitPath => $"GetPeopleTax.png".CardImagePath();
    public override string BetaPortraitPath => $"beta/GetPeopleTax.png".CardImagePath();
}
