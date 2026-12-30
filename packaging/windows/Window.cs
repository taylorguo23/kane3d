using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

#if !TEST
internal sealed class SetupWindow : Form
{
    private static readonly Color Navy = Color.FromArgb(17, 39, 72);
    private static readonly Color Muted = Color.FromArgb(78, 99, 126);
    private static readonly Color Blue = Color.FromArgb(15, 118, 110);
    private static readonly Color Mist = Color.FromArgb(240, 253, 250);
    private readonly Label headline, summary, status;
    private readonly Button action, close;
    private readonly Panel track, fill;
    private bool busy, complete;
#if SETUP
    private readonly CheckBox desktop, menu;
    private const string Verb = "Install";
#else
    private const string Verb = "Uninstall";
#endif

    private T Place<T>(T control, int x, int y, int width, int height) where T : Control
    {
        control.SetBounds(x, y, width, height);
        Controls.Add(control);
        return control;
    }

    private Label Caption(string text, int x, int y, int w, int h, float size, Color color, bool bold)
    {
        return Place(new Label {
            Text = text, UseMnemonic = false, ForeColor = color, AutoEllipsis = true,
            Font = new Font("Segoe UI", size, bold ? FontStyle.Bold : FontStyle.Regular),
            TextAlign = ContentAlignment.MiddleLeft
        }, x, y, w, h);
    }

    private Button Choice(string text, int x, bool primary)
    {
        var button = Place(new Button {
            Text = text, FlatStyle = FlatStyle.Flat, Cursor = Cursors.Hand,
            BackColor = primary ? Blue : Color.White, ForeColor = primary ? Color.White : Navy,
            Font = new Font("Segoe UI", 10, FontStyle.Bold)
        }, x, 352, 116, 40);
        button.FlatAppearance.BorderSize = primary ? 0 : 1;
        button.FlatAppearance.BorderColor = Color.FromArgb(204, 216, 232);
        button.FlatAppearance.MouseOverBackColor = primary ? Color.FromArgb(17, 94, 89) : Mist;
        return button;
    }

    private SetupWindow()
    {
        SuspendLayout();
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Font = new Font("Segoe UI", 10);
        BackColor = Color.White;
        ForeColor = Navy;
        Text = Verb + " " + Engine.Product;
        Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        ClientSize = new Size(548, 422);
        Place(new Panel { BackColor = Blue }, 0, 0, 548, 4);
        Place(new PictureBox { Image = Icon.ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom }, 32, 30, 32, 32);
        Caption(Engine.Product + "   /   " + Engine.Version, 74, 30, 278, 32, 11, Blue, true);
        Caption(Engine.Publisher, 362, 30, 154, 32, 10, Muted, false).TextAlign = ContentAlignment.MiddleRight;
        headline = Caption(Verb + " " + Engine.Product, 28, 78, 492, 44, 21, Navy, true);
#if SETUP
        string description = String.Format("For this account only. Requires about {0:N0} MB of disk space.",
            Math.Ceiling(Engine.Size / 1048576.0));
#else
        string description = "Close Kane3D Studio first. Files you added or changed will be kept.";
#endif
        summary = Caption(description, 30, 122, 488, 48, 10, Muted, false);
        Caption("Installation folder", 30, 176, 486, 24, 9, Navy, true);
        var location = Caption(Engine.Home, 32, 205, 484, 43, 9.5f, Navy, false);
        location.BackColor = Mist;
        location.Padding = new Padding(10, 0, 10, 0);
#if SETUP
        menu = Place(new CheckBox { Text = "Start menu shortcut", Checked = true, Cursor = Cursors.Hand },
                     34, 267, 216, 32);
        desktop = Place(new CheckBox { Text = "Desktop shortcut", Cursor = Cursors.Hand },
                        272, 267, 240, 32);
#endif
        status = Caption("", 30, 262, 490, 40, 10, Muted, false);
        status.Visible = false;
        track = Place(new Panel { BackColor = Mist, Visible = false }, 32, 307, 484, 5);
        fill = new Panel { BackColor = Blue, Dock = DockStyle.Left, Width = 0 };
        track.Controls.Add(fill);
        Place(new Panel { BackColor = Color.FromArgb(221, 230, 242) }, 32, 330, 484, 1);
        close = Choice("Cancel", 388 - 116, false);
        close.Click += delegate { Close(); };
        action = Choice(Verb, 400, true);
        action.Click += delegate { Start(); };
        AcceptButton = action;
        CancelButton = close;
        FormClosing += delegate(object sender, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
        ResumeLayout(false);
    }

    private void Start()
    {
        if (complete)
        {
#if SETUP
            try
            {
                Process.Start(new ProcessStartInfo(Engine.Executable) { WorkingDirectory = Engine.Home, UseShellExecute = false });
            }
            catch (Exception ex) { MessageBox.Show(this, ex.Message, Engine.Product, MessageBoxButtons.OK, MessageBoxIcon.Warning); return; }
#endif
            Close();
            return;
        }
        busy = true;
        action.Enabled = close.Enabled = false;
#if SETUP
        bool makeDesktop = desktop.Checked, makeMenu = menu.Checked;
        desktop.Visible = menu.Visible = false;
        headline.Text = "Installing Kane3D Studio";
        summary.Text = "Setup checks each file as it is installed.";
#else
        headline.Text = "Removing Kane3D Studio";
        summary.Text = "Checking which application files are unchanged.";
#endif
        status.Text = "Preparing";
        status.Visible = track.Visible = true;
        fill.Width = 0;
        var worker = new BackgroundWorker { WorkerReportsProgress = true };
        worker.DoWork += delegate(object sender, DoWorkEventArgs e)
        {
#if SETUP
            e.Result = Engine.Install(makeDesktop, makeMenu, worker.ReportProgress);
#else
            e.Result = Engine.Remove(worker.ReportProgress);
#endif
        };
        worker.ProgressChanged += delegate(object sender, ProgressChangedEventArgs e)
        {
            fill.Width = e.ProgressPercentage * track.Width / 100;
            status.Text = e.UserState + "    " + e.ProgressPercentage + "%";
        };
        worker.RunWorkerCompleted += delegate(object sender, RunWorkerCompletedEventArgs e)
        {
            busy = false;
            action.Enabled = close.Enabled = true;
            worker.Dispose();
            if (e.Error != null)
            {
                headline.Text = Verb + " " + Engine.Product;
                summary.Text = "The operation could not finish. Check the details and try again.";
                action.Text = "Try again";
                status.Visible = track.Visible = false;
#if SETUP
                desktop.Visible = menu.Visible = true;
#endif
                MessageBox.Show(this, e.Error.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            complete = true;
            fill.Width = track.Width;
            status.Text = (string)e.Result;
#if SETUP
            headline.Text = "Kane3D Studio is ready";
            summary.Text = "Select Launch, then Run Simulation in the Studio browser tab.";
            close.Text = "Close";
            action.Text = "Launch";
#else
            headline.Text = "Kane3D Studio removed";
            summary.Text = "Close this window to finish removing the uninstaller.";
            close.Visible = false;
            action.Text = "Close";
            CancelButton = action;
#endif
        };
        worker.RunWorkerAsync();
    }

    [STAThread]
    private static int Main(string[] args)
    {
#if SETUP
        if (args.Length == 2 && args[0] == "--test-extract")
        {
            try { Engine.ExtractForTest(args[1]); return 0; }
            catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
        }
        if (args.Length == 1 && args[0] == "--verify")
        {
            try { Engine.Extract(null, delegate {}); return 0; }
            catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
        }
#endif
        try
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using (var window = new SetupWindow())
            {
                Application.Run(window);
#if REMOVE
                if (window.complete) Engine.FinishRemoval();
#endif
            }
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, Engine.Product, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
#endif
