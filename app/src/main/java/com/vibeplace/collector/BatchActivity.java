package com.vibeplace.collector;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.app.NotificationManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.provider.Settings;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.*;
import org.json.JSONObject;
import java.util.Arrays;
import java.util.Locale;

/** UI for the long-running, checkpointed collector. Passwords never enter preferences or intents. */
public final class BatchActivity extends Activity {
    private static final int BG=0xFFF4F6F3, INK=0xFF173E37, MUTED=0xFF65746D,
            LIME=0xFFD7F281, WHITE=Color.WHITE, PERMISSIONS=61;
    private static TransferSettings credentials;
    private final Handler main=new Handler(Looper.getMainLooper());
    private SharedPreferences prefs;
    private JSONObject context=new JSONObject(), state=new JSONObject();
    private BatchService service;
    private boolean bound, destroyed, connecting;
    private String pendingAction="", connectionMessage="Set up SSH, then test the connection.";
    private LinearLayout root, body;
    private TextView countText, stateText, detailText, contextText, connectionText;
    private EditText countInput, positionInput;
    private Spinner angleInput;
    private CheckBox uploadCheck;
    private ProgressBar progress;
    private Button startButton, pauseButton, retryButton, settingsButton, testButton;
    private int target=20;
    private TransferClient probe;
    private final ServiceConnection binding=new ServiceConnection(){
        @Override public void onServiceConnected(ComponentName name,IBinder binder){
            service=((BatchService.LocalBinder)binder).getService();
            service.setObserver(BatchActivity.this::onState);onState(service.snapshot());
        }
        @Override public void onServiceDisconnected(ComponentName name){service=null;}
    };

    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs=getSharedPreferences("batch_ui",MODE_PRIVATE);
        try{context=new JSONObject(getIntent().getStringExtra("context")==null?"{}":getIntent().getStringExtra("context"));}catch(Exception ignored){}
        if(credentials==null){try{credentials=TransferSettings.fromJson(new JSONObject(prefs.getString("ssh","{}")));}catch(Exception ignored){credentials=new TransferSettings();}}
        target=prefs.getInt("placements_target",20);
        try{JSONObject latest=new BatchStore(this).loadLatest();if(latest!=null)state=latest;}catch(Exception error){connectionMessage="Could not load the batch status: "+error.getMessage();}
        render();
    }
    @Override protected void onStart(){super.onStart();bound=bindService(new Intent(this,BatchService.class),binding,Context.BIND_AUTO_CREATE);}
    @Override protected void onStop(){if(service!=null)service.setObserver(null);if(bound){unbindService(binding);bound=false;}service=null;super.onStop();}
    @Override protected void onDestroy(){destroyed=true;if(probe!=null)probe.cancel();super.onDestroy();}

    public static boolean isActiveStatus(String value){return Arrays.asList("countdown","recording","between_records","packaging","uploading","starting","stopping").contains(value);}
    private boolean active(){return isActiveStatus(state.optString("status"));}
    private boolean incomplete(){return !state.optString("batch_id").isEmpty()&&state.optInt("completed_count")<state.optInt("target_count",1000);}
    private boolean continuing(){return incomplete() && PlacementProtocol.matches(state.optJSONObject("context"));}
    private void onState(JSONObject next){
        if(destroyed)return;
        if(Looper.myLooper()!=Looper.getMainLooper()){main.post(()->onState(next));return;}
        if (next!=null && positionInput!=null && next.optString("batch_id").equals(state.optString("batch_id"))
                && next.optInt("completed_count")>state.optInt("completed_count")) {
            positionInput.setText("");
            angleInput.setSelection(0);
        }
        state=next==null?new JSONObject():next;refreshState();
    }

    private void render(){
        root=column();root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v,i)->{if(Build.VERSION.SDK_INT>=30){android.graphics.Insets b=i.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout());v.setPadding(b.left,b.top,b.right,b.bottom);return WindowInsets.CONSUMED;}v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());return i.consumeSystemWindowInsets();});
        setContentView(root);
        LinearLayout header=row();header.setPadding(dp(20),dp(16),dp(20),dp(12));Button back=button("‹ Back",BG,INK);back.setOnClickListener(v->finish());header.addView(back,new LinearLayout.LayoutParams(dp(75),dp(46)));TextView title=text("Batch collection",23,INK,true);title.setGravity(Gravity.END);header.addView(title,new LinearLayout.LayoutParams(0,-2,1));root.addView(header);
        ScrollView scroll=new ScrollView(this);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));body=column();body.setPadding(dp(24),dp(8),dp(24),dp(24));scroll.addView(body);
        LinearLayout hero=card(INK);hero.addView(text("Placements saved in this batch",14,LIME,true));space(hero,14);countText=text("",42,WHITE,true);hero.addView(countText);space(hero,8);stateText=text("Ready to start",15,WHITE,true);hero.addView(stateText);progress=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);progress.setMax(1000);progress.setProgressTintList(android.content.res.ColorStateList.valueOf(LIME));margins(hero,progress,10,10);detailText=text("",14,0xFFDAE7DF,false);detailText.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);hero.addView(detailText);body.addView(hero);
        space(body,18);contextText=text("",13,INK,false);body.addView(contextText);space(body,8);
        Button editPlacement=button("Choose a surface in Collect",WHITE,INK);editPlacement.setOnClickListener(v->finish());body.addView(editPlacement,new LinearLayout.LayoutParams(-1,dp(44)));
        space(body,20);body.addView(text("Collection plan",17,INK,true));space(body,8);
        countInput=field(body,"Target placements (1–1,000)",Integer.toString(continuing()?state.optInt("target_count",target):target));
        countInput.setInputType(InputType.TYPE_CLASS_NUMBER);
        positionInput=field(body,"Placement location (optional)",continuing()?"":context.optString("placement"));
        body.addView(text("Rotation on the surface (optional)",12,MUTED,false));
        angleInput=new Spinner(this);
        angleInput.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{"Unspecified","0°","90°","180°","270°"}));
        int angle=continuing()?-1:context.optInt("orientation_degrees",-1);
        angleInput.setSelection(angle<0?0:1+angle/90);
        body.addView(angleInput,new LinearLayout.LayoutParams(-1,dp(46)));
        uploadCheck=new CheckBox(this);
        uploadCheck.setText("Upload over SSH when complete");
        uploadCheck.setChecked(continuing()?state.optBoolean("auto_upload"):prefs.getBoolean("placement_auto_upload",!credentials.trustedHostKeySha256.isEmpty()));
        body.addView(uploadCheck);
        connectionText=text("",12,MUTED,false);body.addView(connectionText);
        LinearLayout network=row();
        settingsButton=button("Connection settings",WHITE,INK);
        testButton=button("Test connection",WHITE,INK);
        settingsButton.setOnClickListener(v->editConnection());testButton.setOnClickListener(v->testConnection());
        weighted(network,settingsButton,46);weighted(network,testButton,46);body.addView(network);
        retryButton=button("Upload completed batch",WHITE,INK);
        retryButton.setOnClickListener(v->requestAction("retry"));body.addView(retryButton);
        LinearLayout dock=column();dock.setPadding(dp(24),dp(10),dp(24),dp(16));
        startButton=button("Phone is steady · Start batch",INK,WHITE);
        startButton.setOnClickListener(v->requestAction(continuing()?"resume":"new"));
        dock.addView(startButton,new LinearLayout.LayoutParams(-1,dp(54)));
        pauseButton=button("Pause and keep saved records",0xFFF4DACC,0xFF793818);
        pauseButton.setOnClickListener(v->{if(service!=null)service.pauseBatch();});margins(dock,pauseButton,8,0);root.addView(dock);

        refreshState();root.requestApplyInsets();
    }

    private void refreshState(){
        if(countText==null)return;
        String phase=state.optString("status","ready");
        boolean guided=PlacementProtocol.matches(state.optJSONObject("context"));
        boolean running=active()||state.optBoolean("stopping");
        int done=state.optInt("completed_count"), total=state.optInt("target_count",target);
        countText.setText(guided?done+" / "+total:"0 / "+target);
        progress.setProgress(guided?1000*done/Math.max(1,total):0);
        stateText.setText(guided?phaseName(phase):"Ready");
        String detail=guided?LegacyCollectionText.batchMessage(this,state.optString("progress_text")):"";
        String error=guided?LegacyCollectionText.batchMessage(this,state.optString("last_error")):"";
        if(!error.isEmpty()&&!error.equals(detail))detail+="\n"+error;
        if(detail.isEmpty())detail="Rest the phone face up with its back on the surface. Tap to record a 2-second vibration.";
        JSONObject delivery=state.optJSONObject("delivery");
        if(delivery!=null&&delivery.optBoolean("upload_verified"))detail+="\nVerified: "+delivery.optString("remote_path");
        detailText.setText(detail);
        JSONObject c=continuing()||running?state.optJSONObject("context"):context;
        if(c==null)c=context;
        contextText.setText(c.optString("surface_name","Register a surface first")+"  ·  "+LegacyCollectionText.phoneCase(c.optString("phone_case"))+"\n"
                +LegacyCollectionText.session(c.optString("session_label"))+(c.optBoolean("is_test")?"  ·  Debug placement":"  ·  Dataset placement"));
        String destination = credentials.user.isEmpty() || credentials.host.isEmpty()
                ? "" : credentials.user + "@" + credentials.host + "  ·  " + credentials.remoteDirectory + "\n";
        connectionText.setText(destination + connectionMessage);
        boolean draft=!running&&!continuing();
        countInput.setEnabled(draft);uploadCheck.setEnabled(draft);
        angleInput.setEnabled(!running);positionInput.setEnabled(!running);
        settingsButton.setEnabled(!running&&!connecting);testButton.setEnabled(!running&&!connecting);
        startButton.setVisibility(running?View.GONE:View.VISIBLE);
        startButton.setEnabled(service!=null&&!connecting);
        startButton.setText(continuing()?(done>0?"Moved and steady":"Phone is steady")+" · Record placement #"+(done+1):"Phone is steady · Start new batch");
        pauseButton.setVisibility(running?View.VISIBLE:View.GONE);
        retryButton.setVisibility(!running&&state.has("batch_id")&&done==total&&!"uploaded_awaiting_move".equals(phase)?View.VISIBLE:View.GONE);
        retryButton.setEnabled(service!=null&&!connecting);
    }

    private boolean hasPassword(){return credentials.sshPassword!=null&&credentials.sshPassword.length>0;}
    private String phaseName(String phase) {
        switch(phase) {
            case "countdown": return "Release the phone";
            case "recording": return "Recording";
            case "awaiting_placement": return "Lift the phone and choose a new spot";
            case "paused": return "Paused";
            case "packaging": return "Packing files";
            case "uploading": return "Uploading";
            case "upload_failed": return "Upload pending";
            case "uploaded_awaiting_move": return "Uploaded";
            case "complete": return "Batch saved";
            default: return "Ready";
        }
    }

    private void requestAction(String action) {
        if(service==null){show("The service is starting. Try again in a moment.");return;}
        if(connecting||active()||state.optBoolean("stopping"))return;
        if(action.equals("new")){
            if(context.optString("surface_id").isEmpty()){show("Open Collect and register a surface.");return;}
            try{target=Integer.parseInt(countInput.getText().toString().trim());if(target<1||target>1000)throw new NumberFormatException();}
            catch(NumberFormatException badCount){countInput.setError("Enter a number from 1 to 1,000.");return;}
            prefs.edit().putInt("placements_target",target).putBoolean("placement_auto_upload",uploadCheck.isChecked()).apply();
        }
        boolean willUpload=action.equals("retry")||(action.equals("new")?uploadCheck.isChecked():state.optBoolean("auto_upload",true));
        if(willUpload && !hasPassword()){editConnection();return;}
        if(willUpload && credentials.trustedHostKeySha256.isEmpty()){show("Test the connection and confirm the server fingerprint first.");return;}
        pendingAction=action;
        java.util.ArrayList<String> permissions=new java.util.ArrayList<>();
        if(!action.equals("retry")&&checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED)
            permissions.add(Manifest.permission.RECORD_AUDIO);
        if(Build.VERSION.SDK_INT>=33&&checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED
                && !prefs.getBoolean("placement_notice_requested",false)) {
            permissions.add(Manifest.permission.POST_NOTIFICATIONS);
            prefs.edit().putBoolean("placement_notice_requested",true).apply();
        }
        if(!permissions.isEmpty()){requestPermissions(permissions.toArray(new String[0]),PERMISSIONS);return;}
        performAction();
    }

    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(request,permissions,results);
        if(request!=PERMISSIONS||pendingAction.isEmpty())return;
        if(!pendingAction.equals("retry") && checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){
            pendingAction="";show("Allow microphone access to start collection.");return;
        }
        requestAction(pendingAction);
    }

    private void performAction() {
        try {
            String action=pendingAction;pendingAction="";
            startForegroundService(new Intent(this,BatchService.class).setAction(BatchService.ACTION_BOOT));
            String position=positionInput.getText().toString().trim();
            int angle=(angleInput.getSelectedItemPosition()-1)*90;
            if(action.equals("new"))
                service.startNew(new JSONObject(context.toString()),target,uploadCheck.isChecked(),uploadCheck.isChecked()?credentials:null,position,angle);
            else if(action.equals("resume"))
                service.resumeLatest(state.optBoolean("auto_upload")?credentials:null,position,angle);
            else service.retryDelivery(credentials);
            onState(service.snapshot());
        } catch(Exception e){show(e.getMessage());}
    }

    private void editConnection(){
        ScrollView scroll=new ScrollView(this);LinearLayout form=column();form.setPadding(dp(24),dp(8),dp(24),dp(10));scroll.addView(form);
        EditText host=field(form,"Host",credentials.host),port=field(form,"Port",String.valueOf(credentials.port)),user=field(form,"Username",credentials.user),directory=field(form,"Remote directory (relative to your home directory)",credentials.remoteDirectory);
        port.setInputType(InputType.TYPE_CLASS_NUMBER);
        form.addView(text("SSH password (kept in memory for this session)",12,MUTED,false));EditText password=new EditText(this);password.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);password.setSingleLine(true);password.setSaveEnabled(false);password.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);password.setHint(hasPassword()?"Leave blank to keep the current password":"Enter your password on this phone");form.addView(password,new LinearLayout.LayoutParams(-1,dp(50)));
        space(form,10);TextView fingerprint=text(credentials.trustedHostKeySha256.isEmpty()?"The first connection test shows the server's SHA-256 fingerprint.":"Trusted fingerprint:\n"+credentials.trustedHostKeySha256,11,MUTED,false);fingerprint.setTextIsSelectable(true);form.addView(fingerprint);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("SSH connection settings").setView(scroll).setNegativeButton("Cancel",null).setNeutralButton("Forget password",(d,w)->{credentials.clearSecrets();connectionMessage="Password cleared for this session.";refreshState();}).setPositiveButton("Save",null).create();
        dialog.setOnShowListener(d->{dialog.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            try{String nextHost=host.getText().toString().trim(),nextUser=user.getText().toString().trim(),nextDirectory=directory.getText().toString().trim();int nextPort=Integer.parseInt(port.getText().toString().trim());if(nextHost.isEmpty()||nextUser.isEmpty()||nextDirectory.isEmpty()||nextPort<1||nextPort>65535)throw new IllegalArgumentException("Enter a host, username, directory and valid port.");
                boolean changed=!nextHost.equals(credentials.host)||nextPort!=credentials.port;boolean accountChanged=changed||!nextUser.equals(credentials.user);
                char[] entered=new char[password.length()];password.getText().getChars(0,password.length(),entered,0);
                if(accountChanged||entered.length>0)credentials.clearSecrets();
                credentials.host=nextHost;credentials.port=nextPort;credentials.user=nextUser;credentials.remoteDirectory=nextDirectory;
                if(changed)credentials.trustedHostKeySha256="";
                if(entered.length>0)credentials.sshPassword=entered;password.getText().clear();
                prefs.edit().putString("ssh",credentials.toJson().toString()).apply();connectionMessage="Settings saved. Test the connection.";dialog.dismiss();refreshState();
            }catch(Exception error){show(error.getMessage());}
        });});dialog.setOnDismissListener(d->password.getText().clear());dialog.show();
    }

    private void testConnection(){
        if(connecting||active())return;connecting=true;connectionMessage="Reading the server fingerprint…";refreshState();probe=new TransferClient();
        new Thread(()->{
            try{String presented=probe.inspectHost(credentials);main.post(()->{
                if(destroyed)return;
                if(presented.equals(credentials.trustedHostKeySha256)){testAuthentication();return;}
                connecting=false;refreshState();
                if(!credentials.trustedHostKeySha256.isEmpty()){
                    show("The server fingerprint has changed. Confirm the change with your administrator before reconnecting.\nSaved fingerprint: "+credentials.trustedHostKeySha256+"\nCurrent fingerprint: "+presented);return;
                }
                new AlertDialog.Builder(this).setTitle("Confirm SSH host fingerprint")
                    .setMessage(credentials.host+":"+credentials.port+"\n\n"+presented+"\n\nCheck this fingerprint with the server administrator. Confirm to trust this host key.")
                    .setNegativeButton("Cancel",null).setPositiveButton("Trust and connect",(d,w)->{credentials.trustedHostKeySha256=presented;try{prefs.edit().putString("ssh",credentials.toJson().toString()).apply();}catch(Exception ignored){}testAuthentication();}).show();
            });}catch(Exception e){reportConnectionError(e);}
        },"ssh-fingerprint").start();
    }
    private void testAuthentication(){
        if(!hasPassword()){connecting=false;connectionMessage="Fingerprint saved. Enter your password and test again.";refreshState();return;}
        connecting=true;connectionMessage="Testing SSH and SFTP sign-in…";refreshState();probe=new TransferClient();
        new Thread(()->{try{JSONObject result=probe.testConnection(credentials);main.post(()->{if(destroyed)return;connecting=false;connectionMessage="Connected · SFTP available\n"+result.optString("remote_home",result.optString("home",""));refreshState();});}catch(Exception e){reportConnectionError(e);}},"ssh-connection-test").start();
    }
    private void reportConnectionError(Exception error){main.post(()->{if(destroyed)return;connecting=false;connectionMessage="Connection failed: "+(error.getMessage()==null?error.getClass().getSimpleName():error.getMessage());refreshState();});}
    private void show(String message){if(!destroyed)new AlertDialog.Builder(this).setTitle("VibePlace").setMessage(message==null?"Could not complete the action. Try again.":message).setPositiveButton("OK",null).show();}
    private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    private LinearLayout row(){LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    private TextView text(String value,int sp,int color,boolean bold){TextView t=new TextView(this);t.setText(value);t.setTextSize(sp);t.setTextColor(color);if(bold)t.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));return t;}
    private Button button(String value,int bg,int fg){Button b=new Button(this);b.setText(value);b.setAllCaps(false);b.setTextSize(13);b.setTextColor(fg);b.setBackground(round(bg));b.setMinHeight(0);b.setMinimumHeight(0);b.setMinWidth(0);b.setMinimumWidth(0);b.setPadding(dp(8),dp(5),dp(8),dp(5));b.setStateListAnimator(null);return b;}
    private GradientDrawable round(int color){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(14));return d;}
    private LinearLayout card(int color){LinearLayout c=column();c.setBackground(round(color));c.setPadding(dp(20),dp(20),dp(20),dp(20));return c;}
    private EditText field(LinearLayout parent,String label,String value){parent.addView(text(label,12,MUTED,false));EditText e=new EditText(this);e.setSingleLine(true);e.setText(value);e.setTextSize(14);e.setTextColor(INK);e.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD);parent.addView(e,new LinearLayout.LayoutParams(-1,dp(48)));space(parent,8);return e;}
    private void space(LinearLayout p,int height){p.addView(new View(this),new LinearLayout.LayoutParams(1,dp(height)));}
    private void margins(LinearLayout p,View v,int top,int bottom){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.setMargins(0,dp(top),0,dp(bottom));p.addView(v,lp);}
    private void weighted(LinearLayout p,View v,int height){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,dp(height),1);lp.setMargins(dp(3),0,dp(3),0);p.addView(v,lp);}
    private int dp(float value){return Math.round(value*getResources().getDisplayMetrics().density);}
}
