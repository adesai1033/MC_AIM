package com.mcaim;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.enchantments.Enchantment;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.entity.EntityDamageByEntityEvent;
import org.bukkit.event.entity.PlayerDeathEvent;
import org.bukkit.inventory.ItemStack;
import org.bukkit.plugin.java.JavaPlugin;

import java.util.ArrayList;
import java.util.List;

/**
 * Round management for MC_AIM training. Paper/Spigot 1.8.8, Java 8.
 *
 * Two responsibilities, deliberately kept separate:
 *
 *   1. CONTROL PLANE -- reset rounds on the /mcaim reset command, issued over
 *      RCON by the Python env. Teleports fighters to spawn, restores health,
 *      and hands out an Infinity bow so ammunition never needs tracking.
 *
 *   2. REWARD LOGGING (optional, off by default) -- writes privileged hit and
 *      death events to the console for training-time reward computation, used
 *      only if the audio ding detector proves too noisy in Phase 1.
 *
 * Neither path ever reaches the agent's observation. The agent sees pixels and
 * hears audio; this plugin talks to the trainer, not to the policy. Keeping
 * reward logging behind a config flag makes that boundary explicit -- if it is
 * ever enabled, it must feed the reward computation only.
 */
public class MCAimPlugin extends JavaPlugin implements Listener {

    private boolean logEvents;
    private Location spawnA;
    private Location spawnB;

    @Override
    public void onEnable() {
        saveDefaultConfig();
        this.logEvents = getConfig().getBoolean("log-events", false);
        Bukkit.getPluginManager().registerEvents(this, this);
        getLogger().info("MC_AIM ready (event logging " + (logEvents ? "ON" : "OFF") + ")");
    }

    @Override
    public boolean onCommand(CommandSender sender, Command cmd, String label, String[] args) {
        if (!cmd.getName().equalsIgnoreCase("mcaim")) {
            return false;
        }
        if (args.length == 0) {
            sender.sendMessage("usage: /mcaim <reset|setspawn a|b>");
            return true;
        }

        if (args[0].equalsIgnoreCase("reset")) {
            resetRound();
            sender.sendMessage("MCAIM_RESET_OK");   // parsed by the Python env
            return true;
        }

        if (args[0].equalsIgnoreCase("setspawn") && args.length > 1 && sender instanceof Player) {
            Player p = (Player) sender;
            if (args[1].equalsIgnoreCase("a")) {
                spawnA = p.getLocation();
                getConfig().set("spawn-a", spawnA.serialize());
            } else {
                spawnB = p.getLocation();
                getConfig().set("spawn-b", spawnB.serialize());
            }
            saveConfig();
            sender.sendMessage("spawn " + args[1] + " set");
            return true;
        }
        return false;
    }

    /** Teleport both fighters to spawn, restore health, and re-equip. */
    private void resetRound() {
        List<Player> players = new ArrayList<Player>(Bukkit.getOnlinePlayers());
        for (int i = 0; i < players.size(); i++) {
            Player p = players.get(i);
            Location target = (i % 2 == 0) ? spawnA : spawnB;
            if (target != null) {
                p.teleport(target);
            }
            p.setHealth(p.getMaxHealth());
            p.setFoodLevel(20);
            p.setFireTicks(0);
            p.getInventory().clear();
            p.getInventory().addItem(infinityBow());
            p.getInventory().addItem(new ItemStack(Material.ARROW, 1));
            p.updateInventory();
        }
        if (logEvents) {
            getLogger().info("MCAIM_EVENT round_start players=" + players.size());
        }
    }

    /** Infinity bow plus one arrow: unlimited shots, no ammo bookkeeping. */
    private ItemStack infinityBow() {
        ItemStack bow = new ItemStack(Material.BOW, 1);
        bow.addEnchantment(Enchantment.ARROW_INFINITE, 1);
        return bow;
    }

    // -- optional privileged logging (reward path only) --------------------

    @EventHandler
    public void onDamage(EntityDamageByEntityEvent event) {
        if (!logEvents) {
            return;
        }
        if (!(event.getEntity() instanceof Player)) {
            return;
        }
        Player victim = (Player) event.getEntity();
        // Timestamped so the trainer can align hits with its own decision ticks.
        getLogger().info(String.format(
                "MCAIM_EVENT hit t=%d victim=%s damage=%.2f cause=%s",
                System.currentTimeMillis(), victim.getName(),
                event.getFinalDamage(), event.getCause().name()));
    }

    @EventHandler
    public void onDeath(PlayerDeathEvent event) {
        if (!logEvents) {
            return;
        }
        Player victim = event.getEntity();
        Player killer = victim.getKiller();
        getLogger().info(String.format(
                "MCAIM_EVENT death t=%d victim=%s killer=%s",
                System.currentTimeMillis(), victim.getName(),
                killer == null ? "none" : killer.getName()));
    }
}
